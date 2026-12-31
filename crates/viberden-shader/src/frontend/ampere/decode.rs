//! Ampere `SM_86`/`SM_87` 128-bit SASS instruction decoder and operand extraction.
//!
//! Bitfields verified against `Vibeden/src/shader_recompiler/frontend/ampere/`
//! (`instruction.h`, `classify.h`, `visitor.cpp`, `ampere_isa_table.h`, derived from Mesa NAK).

use crate::contract::ShaderError;

/// Exact byte length of a single Ampere `SM_86`/`SM_87` SASS instruction (128 bits).
pub const AMPERE_INSN_BYTES: usize = 16;

/// Zero general-purpose register (`RZ`).
pub const REG_RZ: u8 = 255;
/// Zero uniform register (`URZ`).
pub const UREG_URZ: u8 = 63;
/// Always-true predicate (`PT` / `UPT`).
pub const PRED_PT: u8 = 7;

/// Guard or operand predicate (`P0..P6`/`PT` or `UP0..UP6`/`UPT`), optionally negated.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AmpereGuard {
    pub index: u8,
    pub negated: bool,
}

impl AmpereGuard {
    /// Always-true guard (`PT` / `UPT`, unnegated).
    pub const ALWAYS: Self = Self {
        index: PRED_PT,
        negated: false,
    };

    /// True when the guard always executes (`@PT` / `@UPT`).
    #[must_use]
    pub const fn is_always_true(self) -> bool {
        self.index == PRED_PT && !self.negated
    }

    /// True when the guard never executes (`@!PT` / `@!UPT`).
    #[must_use]
    pub const fn is_always_false(self) -> bool {
        self.index == PRED_PT && self.negated
    }
}

/// Decoded 128-bit Ampere `SM_86`/`SM_87` instruction word with its byte offset in the code stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AmpereInsn {
    pub offset: u32,
    pub words: [u32; 4],
}

impl AmpereInsn {
    /// Extracts `count` bits (`1..=32`) starting at bit `lo` (`0..128`), returning `0` on OOB.
    #[must_use]
    pub const fn bits(self, lo: u32, count: u32) -> u32 {
        if count == 0 || count > 32 || lo >= 128 {
            return 0;
        }
        let word_idx = (lo / 32) as usize;
        let bit_off = lo % 32;
        let low = match word_idx {
            0 => self.words[0] as u64,
            1 => self.words[1] as u64,
            2 => self.words[2] as u64,
            _ => self.words[3] as u64,
        };
        let high = match word_idx {
            0 => (self.words[1] as u64) << 32,
            1 => (self.words[2] as u64) << 32,
            2 => (self.words[3] as u64) << 32,
            _ => 0,
        };
        let combined = (low | high) >> bit_off;
        let mask = if count == 32 {
            u32::MAX as u64
        } else {
            (1u64 << count).wrapping_sub(1)
        };
        let masked = combined & mask;
        u32::from_le_bytes([
            (masked & 0xFF) as u8,
            ((masked >> 8) & 0xFF) as u8,
            ((masked >> 16) & 0xFF) as u8,
            ((masked >> 24) & 0xFF) as u8,
        ])
    }

    /// 12-bit instruction opcode (`bits[11:0]`).
    #[must_use]
    pub const fn op12(self) -> u32 {
        self.words[0] & 0x0FFF
    }

    /// 3-bit ALU operand form (`bits[11:9]`: 1=reg, 2=imm@src2, 3=cbuf@src2, 4=imm@src1, 5=cbuf@src1, 6=ureg@src1, 7=ureg@src2).
    #[must_use]
    pub const fn form(self) -> u8 {
        ((self.words[0] >> 9) & 0x7) as u8
    }

    /// 9-bit base ALU operation (`bits[8:0]`).
    #[must_use]
    pub const fn base_op(self) -> u16 {
        (self.words[0] & 0x01FF) as u16
    }

    /// 4-bit guard predicate (`bits[15:12]`: index in `[14:12]`, invert in `[15]`).
    #[must_use]
    pub const fn guard(self) -> AmpereGuard {
        AmpereGuard {
            index: ((self.words[0] >> 12) & 0x7) as u8,
            negated: ((self.words[0] >> 15) & 1) != 0,
        }
    }

    /// Secondary predicate operand (`bits[90:87]`) used by `BRA`, `EXIT`, `KILL`, `BSSY`, `BSYNC`, `BREAK`, `CALL`, `RET`.
    #[must_use]
    pub const fn second_pred(self) -> AmpereGuard {
        let raw = self.bits(87, 3);
        AmpereGuard {
            index: (raw & 7) as u8,
            negated: self.bits(90, 1) != 0,
        }
    }

    /// Embedded 23-bit scheduling/stall/scoreboard control word (`bits[127:105]`).
    #[must_use]
    pub const fn sched_bits(self) -> u32 {
        self.bits(105, 23)
    }

    /// Low 64-bit word (used for `ShaderError::UnknownOpcode` reporting).
    #[must_use]
    pub const fn low_u64(self) -> u64 {
        (self.words[0] as u64) | ((self.words[1] as u64) << 32)
    }

    /// Signed 48-bit word-aligned relative byte displacement (`BRA`, `CALL`, `RET`, `BRX`).
    #[must_use]
    pub const fn relative_offset_48(self) -> i64 {
        let raw = ((self.words[1] & !3u32) as u64) | (((self.words[2] & 0x0003_FFFF) as u64) << 32);
        (raw << 14).cast_signed() >> 14
    }

    /// Signed 30-bit word-aligned relative byte displacement (`BSSY`).
    #[must_use]
    pub const fn relative_offset_30(self) -> i64 {
        (self.words[1] & !3u32).cast_signed() as i64
    }

    /// Resolves the target instruction index of a relative `BRA`, `BSSY`, or `CALL` at instruction `index`.
    #[must_use]
    pub fn branch_target(self, index: usize) -> Option<usize> {
        let rel = if self.op12() == 0x945 {
            self.relative_offset_30()
        } else {
            self.relative_offset_48()
        };
        let cur_bytes = i64::try_from(index).ok()?.checked_mul(16)?;
        let target_bytes = cur_bytes.checked_add(16)?.checked_add(rel)?;
        if target_bytes < 0 || target_bytes % 16 != 0 {
            return None;
        }
        usize::try_from(target_bytes / 16).ok()
    }
}

/// Decodes a raw Ampere `SM_86`/`SM_87` instruction byte slice into 128-bit [`AmpereInsn`] entries.
pub fn decode_instructions(code: &[u8]) -> Result<Vec<AmpereInsn>, ShaderError> {
    if code.is_empty() {
        return Err(ShaderError::TruncatedStream {
            expected_min: AMPERE_INSN_BYTES,
            actual: 0,
        });
    }
    if !code.len().is_multiple_of(AMPERE_INSN_BYTES) {
        let rem = code.len() % AMPERE_INSN_BYTES;
        return Err(ShaderError::TruncatedStream {
            expected_min: code
                .len()
                .saturating_add(AMPERE_INSN_BYTES.saturating_sub(rem)),
            actual: code.len(),
        });
    }
    let count = code.len() / AMPERE_INSN_BYTES;
    let mut out = Vec::with_capacity(count);
    for (idx, chunk) in code.as_chunks::<AMPERE_INSN_BYTES>().0.iter().enumerate() {
        let [
            b0,
            b1,
            b2,
            b3,
            b4,
            b5,
            b6,
            b7,
            b8,
            b9,
            b10,
            b11,
            b12,
            b13,
            b14,
            b15,
        ] = *chunk;
        let w0 = u32::from_le_bytes([b0, b1, b2, b3]);
        let w1 = u32::from_le_bytes([b4, b5, b6, b7]);
        let w2 = u32::from_le_bytes([b8, b9, b10, b11]);
        let w3 = u32::from_le_bytes([b12, b13, b14, b15]);
        let offset = u32::try_from(idx.saturating_mul(AMPERE_INSN_BYTES)).unwrap_or(u32::MAX);
        out.push(AmpereInsn {
            offset,
            words: [w0, w1, w2, w3],
        });
    }
    Ok(out)
}

/// Packs 128-bit `[u32; 4]` Ampere instruction words into a little-endian byte stream.
#[must_use]
pub fn pack_instructions(insns: &[[u32; 4]]) -> Vec<u8> {
    let mut out = Vec::with_capacity(insns.len().saturating_mul(AMPERE_INSN_BYTES));
    for words in insns {
        for &w in words {
            out.extend_from_slice(&w.to_le_bytes());
        }
    }
    out
}

/// High-level control-flow class of an Ampere instruction (`Vibeden` `classify.h`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AmpereOpKind {
    Plain,
    Bra,
    Exit,
    Kill,
    Bssy,
    Bsync,
    Break,
    Call,
    Ret,
    Brx,
    Trap,
    Nop,
}

/// Classification metadata for an Ampere 12-bit opcode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AmpereOpInfo {
    pub kind: AmpereOpKind,
    /// True when the instruction only modifies registers/predicates (no memory/IO side effects),
    /// so a non-trivial guard predicate can be lowered via `Select` without splitting blocks.
    pub pure: bool,
    /// True when the instruction runs on the uniform datapath (`UP0..UP6`/`UPT` guard predicate).
    pub uniform: bool,
}

/// Classifies an Ampere 12-bit opcode into control-flow kind, purity, and uniform datapath status.
#[must_use]
pub const fn classify(op12: u32) -> AmpereOpInfo {
    const fn plain(pure: bool, uniform: bool) -> AmpereOpInfo {
        AmpereOpInfo {
            kind: AmpereOpKind::Plain,
            pure,
            uniform,
        }
    }
    const fn cf(kind: AmpereOpKind) -> AmpereOpInfo {
        AmpereOpInfo {
            kind,
            pure: false,
            uniform: false,
        }
    }

    match op12 {
        0x947 => return cf(AmpereOpKind::Bra),
        0x94D => return cf(AmpereOpKind::Exit),
        0x95B => return cf(AmpereOpKind::Kill),
        0x945 => return cf(AmpereOpKind::Bssy),
        0x941 => return cf(AmpereOpKind::Bsync),
        0x942 => return cf(AmpereOpKind::Break),
        0x944 => return cf(AmpereOpKind::Call),
        0x950 => return cf(AmpereOpKind::Ret),
        0x949 | 0x958 => return cf(AmpereOpKind::Brx),
        0x95C => return cf(AmpereOpKind::Trap),
        0x348 | 0x748 | 0x948 | 0x918 | 0x91A => return cf(AmpereOpKind::Nop),
        // Exact pure vector instructions
        0x326 | 0x321 | 0x34E | 0xB82 | 0x805 | 0x301 | 0x822 | 0x3C2 | 0x919 | 0x803 | 0x804
        | 0x81C | 0x202 | 0x802 | 0xA02 | 0xC02 | 0x355 | 0x356 | 0x91C | 0x91F | 0x23A => {
            return plain(true, false);
        }
        // Exact uniform datapath instructions
        0x882 | 0xC82 | 0xAB9 | 0xABB | 0x9C3 | 0x89C | 0x886 | 0x883 | 0x884 => {
            return plain(true, true);
        }
        _ => {}
    }

    let form = (op12 >> 9) & 0x7;
    if form == 0 {
        return plain(false, false);
    }
    let base = op12 & 0x1FF;

    // Uniform ALU ops (forms 1..=7, primarily 1=UR, 2/4=imm, 3/5=cbuf)
    match base {
        0x04D | 0x050 | 0x052 | 0x053 | 0x054 | 0x055 | 0x056 | 0x05A | 0x05B | 0x05C | 0x05D
        | 0x085 | 0x087 | 0x08C | 0x090 | 0x091 | 0x092 | 0x096 | 0x099 | 0x09A | 0x09B | 0x0A4
        | 0x0A5 | 0x0BA | 0x0BD | 0x0BE | 0x0BF => return plain(true, true),
        _ => {}
    }

    // Vector ALU / conversion / half ops
    match base {
        0x002 | 0x007 | 0x008 | 0x009 | 0x00A | 0x00B | 0x00C | 0x010 | 0x011 | 0x012 | 0x013
        | 0x016 | 0x017 | 0x019 | 0x01A | 0x01B | 0x020 | 0x021 | 0x023 | 0x024 | 0x025 | 0x027
        | 0x030 | 0x031 | 0x032 | 0x033 | 0x034 | 0x03E | 0x040 | 0x045 | 0x100 | 0x101 | 0x104
        | 0x105 | 0x106 | 0x107 | 0x108 | 0x109 | 0x10A | 0x10B | 0x110 | 0x111 | 0x112 | 0x113 => {
            plain(true, false)
        }
        _ => plain(false, false),
    }
}

/// Decoded ALU source operand kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OperandKind {
    Reg(u8),
    Ureg(u8),
    Imm(u32),
    Cbuf { bank: u32, byte_offset: u32 },
}

/// Decoded ALU source operand with optional floating/signed modifiers (`abs`, `negate`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Operand {
    pub kind: OperandKind,
    pub abs: bool,
    pub negate: bool,
}

impl Operand {
    /// True when this operand is the architectural zero register (`RZ=255` or `URZ=63`).
    #[must_use]
    pub const fn is_zero_reg(self) -> bool {
        matches!(
            self.kind,
            OperandKind::Reg(REG_RZ) | OperandKind::Ureg(UREG_URZ)
        )
    }
}

/// Extracts the wide operand slot (`bits[63:32]`) according to `insn.form()`.
pub fn extract_wide_slot(insn: &AmpereInsn, modifiers: bool) -> Result<Operand, ShaderError> {
    let mut abs = false;
    let mut negate = false;
    let kind = match insn.form() {
        2 | 4 => OperandKind::Imm(insn.words[1]),
        3 | 5 => {
            let bank = insn.bits(54, 5);
            let byte_offset = insn.bits(38, 16);
            if modifiers {
                abs = insn.bits(62, 1) != 0;
                negate = insn.bits(63, 1) != 0;
            }
            OperandKind::Cbuf { bank, byte_offset }
        }
        6 | 7 => {
            let reg = u8::try_from(insn.bits(32, 6)).unwrap_or(UREG_URZ);
            if modifiers {
                abs = insn.bits(62, 1) != 0;
                negate = insn.bits(63, 1) != 0;
            }
            OperandKind::Ureg(reg)
        }
        _ => {
            return Err(ShaderError::UnsupportedFeature {
                offset: insn.offset,
                detail: "invalid Ampere wide operand form",
            });
        }
    };
    Ok(Operand { kind, abs, negate })
}

/// Extracts logical source operand `which` (`0`, `1`, or `2`) of an ALU-style instruction.
pub fn extract_source(
    insn: &AmpereInsn,
    which: u8,
    uniform_op: bool,
    modifiers: bool,
) -> Result<Operand, ShaderError> {
    let form = insn.form();
    if !(1..=7).contains(&form) {
        return Err(ShaderError::UnsupportedFeature {
            offset: insn.offset,
            detail: "invalid Ampere ALU source form",
        });
    }
    let reg_bits = if uniform_op { 6 } else { 8 };
    let make_reg = |raw: u32| -> OperandKind {
        if uniform_op {
            OperandKind::Ureg(u8::try_from(raw & 0x3F).unwrap_or(UREG_URZ))
        } else {
            OperandKind::Reg(u8::try_from(raw & 0xFF).unwrap_or(REG_RZ))
        }
    };

    if which == 0 {
        let kind = make_reg(insn.bits(24, reg_bits));
        let (abs, negate) = if modifiers {
            (insn.bits(73, 1) != 0, insn.bits(72, 1) != 0)
        } else {
            (false, false)
        };
        return Ok(Operand { kind, abs, negate });
    }

    let wide = if which == 1 {
        matches!(form, 4..=6)
    } else {
        matches!(form, 2 | 3 | 7)
    };
    if wide {
        return extract_wide_slot(insn, modifiers);
    }

    if which == 1 && form == 1 {
        let kind = make_reg(insn.bits(32, reg_bits));
        let (abs, negate) = if modifiers {
            (insn.bits(62, 1) != 0, insn.bits(63, 1) != 0)
        } else {
            (false, false)
        };
        Ok(Operand { kind, abs, negate })
    } else {
        let kind = make_reg(insn.bits(64, reg_bits));
        let (abs, negate) = if modifiers {
            (insn.bits(74, 1) != 0, insn.bits(75, 1) != 0)
        } else {
            (false, false)
        };
        Ok(Operand { kind, abs, negate })
    }
}

/// Decoded packed `FP16x2` source operand (`HADD2`/`HMUL2`/`HFMA2`/`HMNMX2`/`HSETP2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HalfOperand {
    pub kind: OperandKind,
    /// `0` = `H1_H0` (both lanes), `2` = `H0_H0` (broadcast low), `3` = `H1_H1` (broadcast high).
    pub swizzle: u8,
    pub abs: bool,
    pub negate: bool,
}

/// Extracts logical packed `FP16x2` source operand `which` (`0`, `1`, or `2`).
pub fn extract_half_source(insn: &AmpereInsn, which: u8) -> Result<HalfOperand, ShaderError> {
    let form = insn.form();
    if !(1..=7).contains(&form) {
        return Err(ShaderError::UnsupportedFeature {
            offset: insn.offset,
            detail: "invalid Ampere half operand form",
        });
    }
    if which == 0 {
        return Ok(HalfOperand {
            kind: OperandKind::Reg(u8::try_from(insn.bits(24, 8)).unwrap_or(REG_RZ)),
            swizzle: u8::try_from(insn.bits(74, 2)).unwrap_or(0),
            abs: insn.bits(73, 1) != 0,
            negate: insn.bits(72, 1) != 0,
        });
    }
    let wide = if which == 1 {
        matches!(form, 4..=6)
    } else {
        matches!(form, 2 | 3 | 7)
    };
    if wide {
        return match form {
            2 | 4 => Ok(HalfOperand {
                kind: OperandKind::Imm(insn.words[1]),
                swizzle: 0,
                abs: false,
                negate: false,
            }),
            3 | 5 => Ok(HalfOperand {
                kind: OperandKind::Cbuf {
                    bank: insn.bits(54, 5),
                    byte_offset: insn.bits(38, 16),
                },
                swizzle: u8::try_from(insn.bits(60, 2)).unwrap_or(0),
                abs: insn.bits(62, 1) != 0,
                negate: insn.bits(63, 1) != 0,
            }),
            6 | 7 => Ok(HalfOperand {
                kind: OperandKind::Ureg(u8::try_from(insn.bits(32, 6)).unwrap_or(UREG_URZ)),
                swizzle: u8::try_from(insn.bits(60, 2)).unwrap_or(0),
                abs: insn.bits(62, 1) != 0,
                negate: insn.bits(63, 1) != 0,
            }),
            _ => Err(ShaderError::UnsupportedFeature {
                offset: insn.offset,
                detail: "invalid Ampere half wide form",
            }),
        };
    }
    let upper = which == 2 || matches!(form, 2 | 3 | 7);
    if upper {
        Ok(HalfOperand {
            kind: OperandKind::Reg(u8::try_from(insn.bits(64, 8)).unwrap_or(REG_RZ)),
            swizzle: u8::try_from(insn.bits(81, 2)).unwrap_or(0),
            abs: insn.bits(83, 1) != 0,
            negate: insn.bits(84, 1) != 0,
        })
    } else {
        Ok(HalfOperand {
            kind: OperandKind::Reg(u8::try_from(insn.bits(32, 8)).unwrap_or(REG_RZ)),
            swizzle: u8::try_from(insn.bits(60, 2)).unwrap_or(0),
            abs: insn.bits(62, 1) != 0,
            negate: insn.bits(63, 1) != 0,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_pack_roundtrip_and_bit_extraction() {
        let words = [0x0001_7802u32, 0x3F80_0000, 0x0000_0F00, 0x000F_E000];
        let bytes = pack_instructions(&[words]);
        let decoded = decode_instructions(&bytes).unwrap();
        assert_eq!(decoded.len(), 1);
        let insn = decoded[0];
        assert_eq!(insn.offset, 0);
        assert_eq!(insn.op12(), 0x802);
        assert_eq!(insn.form(), 4);
        assert_eq!(insn.base_op(), 0x002);
        assert!(insn.guard().is_always_true());
        assert_eq!(insn.bits(16, 8), 1);
        assert_eq!(insn.bits(32, 32), 0x3F80_0000);
        assert_eq!(insn.bits(72, 4), 0xF);
    }

    #[test]
    fn relative_branch_offsets_decode_forward_and_backward() {
        // BRA forward +32 bytes (+2 instructions) from index 1 -> target index 4
        let fwd = AmpereInsn {
            offset: 16,
            words: [0x0000_7947, 32u32, 0, 0],
        };
        assert_eq!(fwd.branch_target(1), Some(4));

        // BRA backward -32 bytes (-2 instructions) from index 3 -> target index 2
        let bwd_rel = (-32i64).cast_unsigned();
        let bwd = AmpereInsn {
            offset: 48,
            words: [
                0x0000_7947,
                (bwd_rel & 0xFFFF_FFFF) as u32,
                ((bwd_rel >> 32) & 0x0003_FFFF) as u32,
                0,
            ],
        };
        assert_eq!(bwd.branch_target(3), Some(2));

        // BSSY 30-bit forward +48 bytes from index 0 -> target index 4
        let bssy = AmpereInsn {
            offset: 0,
            words: [0x0000_7945, 48u32, 0, 0],
        };
        assert_eq!(bssy.branch_target(0), Some(4));
    }

    #[test]
    fn decode_rejects_empty_and_unaligned_streams() {
        assert!(matches!(
            decode_instructions(&[]),
            Err(ShaderError::TruncatedStream { .. })
        ));
        assert!(matches!(
            decode_instructions(&[0u8; 12]),
            Err(ShaderError::TruncatedStream { .. })
        ));
    }
}
