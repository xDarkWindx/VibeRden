//! Jump tables of `BRX` (`0x949`) and `BRXU` (`0x958`), the Ampere indirect branches to an address
//! held in a general-purpose or uniform register.
//!
//! NVIDIA's SASS compiler stores jump targets in a constant buffer and loads one with:
//! `IMNMX`/`UISETP+USEL` clamp -> `SHF.L 2`/`IMAD * 4`/`LEA << 2` -> `LDC`/`ULDC c[bank][idx + base]` -> `BRX`/`BRXU`.
//!
//! Mirrors [`crate::frontend::maxwell::jump_table`]: callers resolve the constant-buffer table words
//! before translation via [`attach_jump_tables`] (which appends a 16-byte-aligned trailer to the
//! shader code stream so [`crate::ShaderCacheKey`] automatically hashes the table contents), or
//! inspect sites directly via [`discover_jump_tables`].

use std::collections::BTreeMap;

use crate::contract::{MAX_UBOS_PER_STAGE, ShaderError};
use crate::frontend::ampere::decode::{
    AMPERE_INSN_BYTES, AmpereInsn, AmpereOpKind, PRED_PT, REG_RZ, UREG_URZ, classify,
    decode_instructions,
};

/// Trailer magic marking Ampere code followed by resolved jump table entries (`"VBRABR01"` LE).
const AMPERE_TRAILER_MAGIC: u64 = 0x3130_5242_4152_4256;
const TRAILER_BYTES: usize = 16;
const MAX_TABLE_ENTRIES: u32 = 1024;
const MAX_CLAMP_SCANBACK: usize = 8;

/// Constant-buffer jump table metadata discovered for one Ampere `BRX` or `BRXU` instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AmpereJumpTable {
    /// Byte offset of the `BRX`/`BRXU` instruction within the Ampere code stream.
    pub branch_offset: u32,
    /// Register (`R0..254` or `UR0..62`) read by `BRX`/`BRXU`.
    pub register: u8,
    /// `true` for `BRXU` (`UR` register file), `false` for `BRX` (`R` register file).
    pub uniform: bool,
    /// Constant buffer bank (`0..32`) holding the 32-bit jump table entries.
    pub bank: u32,
    /// Byte offset of entry `0` within `bank`.
    pub byte_offset: u32,
    /// Number of 32-bit entries (`1..=1024`).
    pub entries: u32,
    /// Signed 48-bit relative base displacement encoded in `BRX`/`BRXU`.
    displacement: i64,
}

impl AmpereJumpTable {
    /// Resolves the byte offset of the destination instruction for raw 32-bit table word `entry`.
    ///
    /// On Ampere SM86/SM87, `BRX` branches to `(branch_offset + 16) + displacement + sign_extend(entry)`.
    /// When the compiler emits self-relative `BRX` (`branch_offset + 16 + displacement == 0`),
    /// `target(entry)` equals `entry`.
    #[must_use]
    pub fn target(&self, entry: u32) -> Option<u32> {
        let target = i64::from(entry.cast_signed())
            .checked_add(i64::from(self.branch_offset))?
            .checked_add(16)?
            .checked_add(self.displacement)?;
        u32::try_from(target).ok().filter(|t| t.is_multiple_of(16))
    }
}

/// Resolved indirect branch targets for one `BRX`/`BRXU` site (instruction indices).
#[derive(Debug, Clone)]
pub(super) struct IndirectBranch {
    pub(super) register: u8,
    pub(super) uniform: bool,
    pub(super) targets: Vec<(u32, usize)>,
}

/// Checks whether `insn` unconditionally writes `reg` in the vector (`!uniform`) or uniform file.
fn writes_reg(insn: &AmpereInsn, reg: u8, uniform: bool) -> bool {
    let op = insn.op12();
    let info = classify(op);
    if !info.pure || info.uniform != uniform {
        return false;
    }
    let dst = if uniform {
        u8::try_from(insn.bits(16, 6)).unwrap_or(UREG_URZ)
    } else {
        u8::try_from(insn.bits(16, 8)).unwrap_or(REG_RZ)
    };
    dst == reg
}

/// Traces backward from `branch_idx` (`BRX` `0x949` or `BRXU` `0x958`) to locate its constant-buffer
/// load (`LDC`/`ULDC`), scale-by-4 (`SHF`/`IMAD`/`LEA`), and clamp (`IMNMX`/`UISETP+USEL`/`ISETP+SEL`).
fn trace_table(insns: &[AmpereInsn], branch_idx: usize) -> Option<AmpereJumpTable> {
    let brx = insns.get(branch_idx)?;
    let op = brx.op12();
    if !matches!(op, 0x949 | 0x958) || !brx.guard().is_always_true() {
        return None;
    }
    let branch_uniform = op == 0x958;
    let branch_reg = if branch_uniform {
        u8::try_from(brx.bits(24, 6)).ok()?
    } else {
        u8::try_from(brx.bits(24, 8)).ok()?
    };
    if (branch_uniform && branch_reg >= UREG_URZ) || (!branch_uniform && branch_reg == REG_RZ) {
        return None;
    }

    // 1. Find the LDC (0xB82) or indexed ULDC (0xABB) loading the jump table word, following up to 2
    //    unconditional register copies (MOV 0x202 / MOV UR 0xC02 / UMOV 0xC82).
    let (load_idx, bank, byte_offset, selector_reg, selector_uniform) =
        find_table_load(insns, branch_idx, branch_reg, branch_uniform)?;
    if bank >= MAX_UBOS_PER_STAGE || !byte_offset.is_multiple_of(4) {
        return None;
    }

    // 2. Find the scale-by-4 instruction producing `selector_reg` (`SHF.L 2`, `IMAD * 4`, `LEA << 2`).
    let (scale_idx, bounded_reg) =
        find_stride4_scale(insns, load_idx, selector_reg, selector_uniform)?;

    // 3. Find the upper-bound clamp producing `bounded_reg` (`IMNMX`/`UIMNMX` or `UISETP+USEL`/`ISETP+SEL`).
    let max_index = find_index_clamp(insns, scale_idx, bounded_reg, selector_uniform)?;
    let entries = max_index.checked_add(1)?;
    if !(2..=MAX_TABLE_ENTRIES).contains(&entries) {
        return None;
    }

    Some(AmpereJumpTable {
        branch_offset: brx.offset,
        register: branch_reg,
        uniform: branch_uniform,
        bank,
        byte_offset,
        entries,
        displacement: brx.relative_offset_48(),
    })
}

fn find_table_load(
    insns: &[AmpereInsn],
    end_idx: usize,
    mut reg: u8,
    mut uniform: bool,
) -> Option<(usize, u32, u32, u8, bool)> {
    let mut limit = end_idx;
    for _hops in 0..3 {
        let mut found = None;
        for idx in (0..limit).rev() {
            let insn = insns.get(idx)?;
            let op = insn.op12();
            if !insn.guard().is_always_true() {
                continue;
            }
            if !uniform && op == 0xB82 {
                let dst = u8::try_from(insn.bits(16, 8)).unwrap_or(REG_RZ);
                if dst == reg {
                    let width = insn.bits(73, 3);
                    let mode = insn.bits(78, 2);
                    let bindless = insn.bits(91, 1);
                    if width == 4 && mode == 0 && bindless == 0 {
                        let bank = insn.bits(54, 5);
                        let byte_offset = insn.bits(38, 16);
                        let sel = u8::try_from(insn.bits(24, 8)).ok()?;
                        return Some((idx, bank, byte_offset, sel, false));
                    }
                    return None;
                }
            } else if uniform && op == 0xABB {
                let dst = u8::try_from(insn.bits(16, 6)).unwrap_or(UREG_URZ);
                if dst == reg {
                    let width = insn.bits(73, 3);
                    if width == 4 {
                        let bank = insn.bits(54, 5);
                        let byte_offset = insn.bits(38, 16);
                        let sel = u8::try_from(insn.bits(24, 6)).ok()?;
                        return Some((idx, bank, byte_offset, sel, true));
                    }
                    return None;
                }
            } else if !uniform && op == 0x202 && u8::try_from(insn.bits(16, 8)).ok() == Some(reg) {
                let src = u8::try_from(insn.bits(32, 8)).ok()?;
                found = Some((idx, src, false));
                break;
            } else if insn.bits(91, 1) != 0
                && ((!uniform && op == 0xC02 && u8::try_from(insn.bits(16, 8)).ok() == Some(reg))
                    || (uniform && op == 0xC82 && u8::try_from(insn.bits(16, 6)).ok() == Some(reg)))
            {
                let src = u8::try_from(insn.bits(32, 6)).ok()?;
                found = Some((idx, src, true));
                break;
            } else if writes_reg(insn, reg, uniform) {
                return None;
            }
        }
        let (next_limit, next_reg, next_uniform) = found?;
        limit = next_limit;
        reg = next_reg;
        uniform = next_uniform;
    }
    None
}

fn find_stride4_scale(
    insns: &[AmpereInsn],
    end_idx: usize,
    selector_reg: u8,
    uniform: bool,
) -> Option<(usize, u8)> {
    for idx in (0..end_idx).rev() {
        let insn = insns.get(idx)?;
        if !insn.guard().is_always_true() {
            continue;
        }
        let op = insn.op12();
        if uniform {
            let dst = u8::try_from(insn.bits(16, 6)).unwrap_or(UREG_URZ);
            if dst != selector_reg {
                continue;
            }
            // USHF.L dst, src, 2, URZ (0x899)
            let is_ushf_l2 = op == 0x899
                && insn.words[1] == 2
                && insn.bits(76, 1) == 0
                && insn.bits(64, 6) == u32::from(UREG_URZ);
            // UIMAD dst, src, 4, URZ (0x8A4)
            let is_uimad_mul4 = op == 0x8A4
                && insn.words[1] == 4
                && insn.bits(64, 6) == u32::from(UREG_URZ)
                && insn.bits(73, 1) == 0;
            // ULEA dst, src, URZ/0, 2 (0x291 / 0x891)
            let is_ulea_l2 = (op == 0x291
                && insn.bits(32, 6) == u32::from(UREG_URZ)
                && insn.bits(64, 6) == u32::from(UREG_URZ)
                && insn.bits(75, 5) == 2
                && insn.bits(80, 1) == 0)
                || (op == 0x891
                    && insn.words[1] == 0
                    && insn.bits(64, 6) == u32::from(UREG_URZ)
                    && insn.bits(75, 5) == 2
                    && insn.bits(80, 1) == 0);
            if is_ushf_l2 || is_uimad_mul4 || is_ulea_l2 {
                let src = u8::try_from(insn.bits(24, 6)).ok()?;
                return Some((idx, src));
            }
            if writes_reg(insn, selector_reg, true) {
                return None;
            }
        } else {
            let dst = u8::try_from(insn.bits(16, 8)).unwrap_or(REG_RZ);
            if dst != selector_reg {
                continue;
            }
            // SHF.L.U32 dst, src, 2, RZ (0x819)
            let is_shf_l2 = op == 0x819
                && insn.words[1] == 2
                && insn.bits(76, 1) == 0
                && insn.bits(64, 8) == u32::from(REG_RZ);
            // IMAD.SHL / IMAD dst, src, 4, RZ (0x824)
            let is_imad_mul4 = op == 0x824
                && insn.words[1] == 4
                && insn.bits(64, 8) == u32::from(REG_RZ)
                && insn.bits(73, 1) == 0;
            // LEA dst, src, RZ/0, 2 (0x211 / 0x811)
            let is_lea_l2 = (op == 0x211
                && insn.bits(32, 8) == u32::from(REG_RZ)
                && insn.bits(64, 8) == u32::from(REG_RZ)
                && insn.bits(75, 5) == 2
                && insn.bits(80, 1) == 0)
                || (op == 0x811
                    && insn.words[1] == 0
                    && insn.bits(64, 8) == u32::from(REG_RZ)
                    && insn.bits(75, 5) == 2
                    && insn.bits(80, 1) == 0);
            if is_shf_l2 || is_imad_mul4 || is_lea_l2 {
                let src = u8::try_from(insn.bits(24, 8)).ok()?;
                return Some((idx, src));
            }
            if writes_reg(insn, selector_reg, false) {
                return None;
            }
        }
    }
    None
}

fn find_index_clamp(
    insns: &[AmpereInsn],
    end_idx: usize,
    bounded_reg: u8,
    uniform: bool,
) -> Option<u32> {
    for idx in (0..end_idx).rev() {
        let insn = insns.get(idx)?;
        if !insn.guard().is_always_true() {
            continue;
        }
        let op = insn.op12();
        if uniform {
            let dst = u8::try_from(insn.bits(16, 6)).unwrap_or(UREG_URZ);
            if dst != bounded_reg {
                continue;
            }
            // UIMNMX dst, src, max_imm, UPT (0x885)
            if op == 0x885
                && insn.bits(87, 4) == u32::from(PRED_PT)
                && insn.words[1] >= 1
                && insn.words[1] < MAX_TABLE_ENTRIES
            {
                return Some(insn.words[1]);
            }
            // UISETP (0x88C) + USEL (0x887) unsigned clamp with 8-instruction scan-back.
            if op == 0x887
                && insn.words[1] >= 1
                && insn.words[1] < MAX_TABLE_ENTRIES
                && let Some(max_imm) = match_setp_sel_clamp(insns, idx, true)
            {
                return Some(max_imm);
            }
            if writes_reg(insn, bounded_reg, true) {
                return None;
            }
        } else {
            let dst = u8::try_from(insn.bits(16, 8)).unwrap_or(REG_RZ);
            if dst != bounded_reg {
                continue;
            }
            // IMNMX dst, src, max_imm, PT (0x817): MIN when pred == PT (bits 87..90 == 7).
            if op == 0x817
                && insn.bits(87, 4) == u32::from(PRED_PT)
                && insn.words[1] >= 1
                && insn.words[1] < MAX_TABLE_ENTRIES
            {
                return Some(insn.words[1]);
            }
            // ISETP (0x80C) + SEL (0x807) unsigned clamp within MAX_CLAMP_SCANBACK instructions.
            if op == 0x807
                && insn.words[1] >= 1
                && insn.words[1] < MAX_TABLE_ENTRIES
                && let Some(max_imm) = match_setp_sel_clamp(insns, idx, false)
            {
                return Some(max_imm);
            }
            if writes_reg(insn, bounded_reg, false) {
                return None;
            }
        }
    }
    None
}

/// Recognizes `UISETP UPp, URa, max_imm; ...; USEL URd, URa, max_imm, UPp` (or GPR `ISETP + SEL`)
/// within `MAX_CLAMP_SCANBACK` instructions (matching `Vibeden` commit `e89a8f16`).
fn match_setp_sel_clamp(insns: &[AmpereInsn], sel_idx: usize, uniform: bool) -> Option<u32> {
    let sel = insns.get(sel_idx)?;
    let cond_pred = sel.bits(87, 3);
    let cond_neg = sel.bits(90, 1) != 0;
    if cond_pred >= u32::from(PRED_PT) {
        return None;
    }
    let reg_bits = if uniform { 6 } else { 8 };
    let src_a = sel.bits(24, reg_bits);
    let max_imm = sel.words[1];
    let setp_op = if uniform { 0x88C } else { 0x80C };

    for back in 1..=MAX_CLAMP_SCANBACK {
        let Some(cmp_idx) = sel_idx.checked_sub(back) else {
            break;
        };
        let earlier = insns.get(cmp_idx)?;
        let eop = earlier.op12();
        if eop == setp_op {
            if !earlier.guard().is_always_true()
                || earlier.bits(24, reg_bits) != src_a
                || earlier.words[1] != max_imm
            {
                return None;
            }
            let signed = earlier.bits(73, 1) != 0;
            let cmp_code = earlier.bits(76, 3);
            let dst_p0 = earlier.bits(81, 3);
            let dst_p1 = earlier.bits(84, 3);
            if signed {
                return None;
            }
            // Normal form: `UISETP.LT.U32 UPp, URa, max_imm; USEL URd, URa, max_imm, UPp`
            // (selects URa when URa < max_imm (or <=), else max_imm).
            // Inverted form: `UISETP.GE.U32 UPp, URa, max_imm; USEL URd, URa, max_imm, !UPp`
            // (or via complementary predicate dst_p1).
            let lt_or_le = matches!(cmp_code, 1 | 3);
            let ge_or_gt = matches!(cmp_code, 4 | 6);
            let p0_match = dst_p0 == cond_pred && if cond_neg { ge_or_gt } else { lt_or_le };
            let p1_match = dst_p1 == cond_pred && if cond_neg { lt_or_le } else { ge_or_gt };
            return (p0_match || p1_match).then_some(max_imm);
        }
        // Stop scanning if control flow or conflicting datapath instructions intervene.
        let info = classify(eop);
        if info.kind != AmpereOpKind::Plain && info.kind != AmpereOpKind::Nop {
            break;
        }
        if uniform {
            let datapath = eop & 0x1FF;
            if (0x080..=0x0BF).contains(&datapath) || (0x1C2..=0x1C4).contains(&datapath) {
                break;
            }
        }
    }
    None
}

fn trace_tables(insns: &[AmpereInsn]) -> Vec<AmpereJumpTable> {
    insns
        .iter()
        .enumerate()
        .filter(|(_, insn)| matches!(insn.op12(), 0x949 | 0x958))
        .filter_map(|(idx, _)| trace_table(insns, idx))
        .collect()
}

/// Discovers all Ampere `BRX`/`BRXU` constant-buffer jump tables referenced by `code`.
///
/// Accepts raw Ampere 128-bit instruction bytes (without the 80-byte SPH header). Any trailer
/// previously appended by [`attach_jump_tables`] is ignored.
#[must_use]
pub fn discover_jump_tables(code: &[u8]) -> Vec<AmpereJumpTable> {
    let (raw_code, _) = split_jump_tables(code);
    let Ok(insns) = decode_instructions(raw_code) else {
        return Vec::new();
    };
    trace_tables(&insns)
}

/// Resolves all Ampere `BRX`/`BRXU` jump tables used by `shader[code_start..]` using
/// `read_word(bank, byte_offset)` and appends a 16-byte-aligned trailer to `shader`.
///
/// Code without `BRX`/`BRXU` (or already carrying a trailer) is left untouched. Because the table
/// words are appended to the shader byte slice, [`crate::ShaderCacheKey`] automatically hashes
/// the resolved jump table contents alongside the bytecode.
pub fn attach_jump_tables<E>(
    shader: &mut Vec<u8>,
    code_start: usize,
    mut read_word: impl FnMut(u32, u32) -> Result<u32, E>,
) -> Result<(), E> {
    let code = shader.get(code_start..).unwrap_or_default();
    let (raw_code, existing) = split_jump_tables(code);
    if !existing.is_empty() {
        return Ok(());
    }
    let has_brx = raw_code
        .as_chunks::<AMPERE_INSN_BYTES>()
        .0
        .iter()
        .any(|chunk| {
            let [b0, b1, ..] = *chunk;
            let op12 = u32::from(u16::from_le_bytes([b0, b1]) & 0x0FFF);
            matches!(op12, 0x949 | 0x958)
        });
    if !has_brx {
        return Ok(());
    }
    let Ok(insns) = decode_instructions(raw_code) else {
        return Ok(());
    };
    let tables = trace_tables(&insns);
    if tables.is_empty() {
        return Ok(());
    }
    let mut entries = Vec::new();
    for table in tables {
        for index in 0..table.entries {
            let offset = table.byte_offset.saturating_add(index.saturating_mul(4));
            entries.push(read_word(table.bank, offset)?);
        }
    }
    let count = u64::try_from(entries.len()).unwrap_or(u64::MAX);
    // Pad to a multiple of 4 u32s (16 bytes) to preserve 16-byte Ampere stream alignment.
    let padded_len = entries.len().next_multiple_of(4);
    entries.resize(padded_len, 0);
    for entry in entries {
        shader.extend_from_slice(&entry.to_le_bytes());
    }
    shader.extend_from_slice(&count.to_le_bytes());
    shader.extend_from_slice(&AMPERE_TRAILER_MAGIC.to_le_bytes());
    Ok(())
}

/// Splits any trailer appended by [`attach_jump_tables`] from an Ampere code slice.
pub(super) fn split_jump_tables(code: &[u8]) -> (&[u8], Vec<u32>) {
    let split = || {
        let body_len = code.len().checked_sub(TRAILER_BYTES)?;
        let (body, trailer) = code.split_at_checked(body_len)?;
        let [count_bytes, magic_bytes] = trailer.as_chunks::<8>().0 else {
            return None;
        };
        if u64::from_le_bytes(*magic_bytes) != AMPERE_TRAILER_MAGIC {
            return None;
        }
        let count = usize::try_from(u64::from_le_bytes(*count_bytes)).ok()?;
        let padded = count.checked_next_multiple_of(4)?.checked_mul(4)?;
        let (raw_code, table) = body.split_at_checked(body.len().checked_sub(padded)?)?;
        let entries = table
            .as_chunks::<4>()
            .0
            .iter()
            .take(count)
            .map(|e| u32::from_le_bytes(*e))
            .collect();
        Some((raw_code, entries))
    };
    split().unwrap_or((code, Vec::new()))
}

/// Resolves every tracked `BRX`/`BRXU` in `insns` from `entries`, keyed by branch byte offset.
pub(super) fn indirect_branches(
    insns: &[AmpereInsn],
    entries: &[u32],
) -> Result<BTreeMap<u32, IndirectBranch>, ShaderError> {
    let mut branches = BTreeMap::new();
    if entries.is_empty() {
        return Ok(branches);
    }
    let mut rest = entries;
    for table in trace_tables(insns) {
        let unsupported = |detail| ShaderError::UnsupportedFeature {
            offset: table.branch_offset,
            detail,
        };
        let len = usize::try_from(table.entries).unwrap_or(usize::MAX);
        let (mine, others) = rest
            .split_at_checked(len)
            .ok_or_else(|| unsupported("Ampere BRX jump table shorter than its index range"))?;
        rest = others;
        let mut targets = BTreeMap::new();
        for &entry in mine {
            let target_off = table.target(entry).ok_or_else(|| {
                unsupported("Ampere BRX jump table entry is misaligned or out of range")
            })?;
            let target_idx = usize::try_from(target_off / 16).unwrap_or(usize::MAX);
            if target_idx >= insns.len() {
                return Err(unsupported(
                    "Ampere BRX jump table entry targets outside shader stream",
                ));
            }
            targets.insert(entry, target_idx);
        }
        branches.insert(
            table.branch_offset,
            IndirectBranch {
                register: table.register,
                uniform: table.uniform,
                targets: targets.into_iter().collect(),
            },
        );
    }
    Ok(branches)
}
