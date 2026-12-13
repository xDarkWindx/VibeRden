//! Maxwell `SM_53` SASS instruction opcode and predicate decoder.
//!
//! Bit encodings verified against `Vibeden/src/shader_recompiler/frontend/maxwell/maxwell.inc`.

use crate::contract::ShaderError;

/// Maxwell guard predicate encoded in instruction bits `[19:16]` (`index = [18:16]`, `neg = [19]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MaxwellPredicate {
    /// Predicate register `0..=6`, or `7` (`PT`, always true).
    pub index: u8,
    /// When true, predicate is negated (`@!Pn`; `@!PT` is always false).
    pub negated: bool,
}

impl MaxwellPredicate {
    /// Unconditional predicate (`@PT`).
    pub const PT: Self = Self {
        index: 7,
        negated: false,
    };

    /// Extracts the guard predicate from bits `[19:16]` of a 64-bit Maxwell SASS word.
    #[must_use]
    pub fn from_insn(raw: u64) -> Self {
        let field = u8::try_from((raw >> 16) & 0x0F).unwrap_or(7);
        Self {
            index: field & 0x07,
            negated: (field & 0x08) != 0,
        }
    }

    /// True if the predicate is unconditionally true (`@PT`).
    #[must_use]
    pub const fn is_always_true(self) -> bool {
        self.index == 7 && !self.negated
    }

    /// True if the predicate is unconditionally false (`@!PT`).
    #[must_use]
    pub const fn is_always_false(self) -> bool {
        self.index == 7 && self.negated
    }
}

/// Supported Maxwell `SM_53` SASS opcodes (Stage 1 core set).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MaxwellOpcode {
    Nop,
    Exit,
    Kil,
    Bra,
    MovReg,
    MovCbuf,
    MovImm,
    Mov32i,
    Ldc,
    Ald,
    Ast,
    Ipa,
    FaddReg,
    FaddCbuf,
    FaddImm,
    FmulReg,
    FmulCbuf,
    FmulImm,
    FfmaReg,
    FfmaCr,
    FfmaRc,
    FfmaImm,
    IaddReg,
    IaddCbuf,
    IaddImm,
    Iadd3Reg,
    Iadd3Cbuf,
    Iadd3Imm,
    LopReg,
    LopCbuf,
    LopImm,
    Lop3Reg,
    Lop3Cbuf,
    Lop3Imm,
    SelReg,
    SelCbuf,
    SelImm,
    FsetpReg,
    FsetpCbuf,
    FsetpImm,
    IsetpReg,
    IsetpCbuf,
    IsetpImm,
}

/// Decoded Maxwell `SM_53` instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MaxwellInsn {
    pub offset: u32,
    pub raw: u64,
    pub opcode: MaxwellOpcode,
    pub pred: MaxwellPredicate,
}

/// Encoding table ordered from most-specific bitmask to least-specific (matching `maxwell.inc`).
const OPCODE_TABLE: &[(u16, u16, MaxwellOpcode)] = &[
    // 13-bit prefix masks (bits 63..51)
    (0xFFF8, 0xEFD8, MaxwellOpcode::Ald),
    (0xFFF8, 0xEFF0, MaxwellOpcode::Ast),
    (0xFFF8, 0x4C58, MaxwellOpcode::FaddCbuf),
    (0xFFF8, 0x5C58, MaxwellOpcode::FaddReg),
    (0xFFF8, 0x4C68, MaxwellOpcode::FmulCbuf),
    (0xFFF8, 0x5C68, MaxwellOpcode::FmulReg),
    (0xFFF8, 0x4C10, MaxwellOpcode::IaddCbuf),
    (0xFFF8, 0x5C10, MaxwellOpcode::IaddReg),
    (0xFFF8, 0xEF90, MaxwellOpcode::Ldc),
    (0xFFF8, 0x5BE0, MaxwellOpcode::Lop3Reg),
    (0xFFF8, 0x4C40, MaxwellOpcode::LopCbuf),
    (0xFFF8, 0x5C40, MaxwellOpcode::LopReg),
    (0xFFF8, 0x4C98, MaxwellOpcode::MovCbuf),
    (0xFFF8, 0x5C98, MaxwellOpcode::MovReg),
    (0xFFF8, 0x50B0, MaxwellOpcode::Nop),
    (0xFFF8, 0x4CA0, MaxwellOpcode::SelCbuf),
    (0xFFF8, 0x5CA0, MaxwellOpcode::SelReg),
    // 12-bit prefix masks (bits 63..52)
    (0xFFF0, 0xE240, MaxwellOpcode::Bra),
    (0xFFF0, 0xE300, MaxwellOpcode::Exit),
    (0xFFF0, 0xE330, MaxwellOpcode::Kil),
    (0xFFF0, 0x0100, MaxwellOpcode::Mov32i),
    (0xFFF0, 0x4BB0, MaxwellOpcode::FsetpCbuf),
    (0xFFF0, 0x5BB0, MaxwellOpcode::FsetpReg),
    (0xFFF0, 0x4CC0, MaxwellOpcode::Iadd3Cbuf),
    (0xFFF0, 0x5CC0, MaxwellOpcode::Iadd3Reg),
    (0xFFF0, 0x4B60, MaxwellOpcode::IsetpCbuf),
    (0xFFF0, 0x5B60, MaxwellOpcode::IsetpReg),
    // 12-bit immediate masks with bit 56 (imm20 sign) wildcarded
    (0xFEF8, 0x3858, MaxwellOpcode::FaddImm),
    (0xFEF8, 0x3868, MaxwellOpcode::FmulImm),
    (0xFEF8, 0x3810, MaxwellOpcode::IaddImm),
    (0xFEF8, 0x3840, MaxwellOpcode::LopImm),
    (0xFEF8, 0x3898, MaxwellOpcode::MovImm),
    (0xFEF8, 0x38A0, MaxwellOpcode::SelImm),
    (0xFEF0, 0x36B0, MaxwellOpcode::FsetpImm),
    (0xFEF0, 0x38C0, MaxwellOpcode::Iadd3Imm),
    (0xFEF0, 0x3660, MaxwellOpcode::IsetpImm),
    // 9-bit / 8-bit / 7-bit / 6-bit masks
    (0xFF80, 0x4980, MaxwellOpcode::FfmaCr),
    (0xFF80, 0x5180, MaxwellOpcode::FfmaRc),
    (0xFF80, 0x5980, MaxwellOpcode::FfmaReg),
    (0xFE80, 0x3280, MaxwellOpcode::FfmaImm),
    (0xFF00, 0xE000, MaxwellOpcode::Ipa),
    (0xFE00, 0x0200, MaxwellOpcode::Lop3Cbuf),
    (0xFC00, 0x3C00, MaxwellOpcode::Lop3Imm),
];

/// Decodes a single 64-bit Maxwell `SM_53` SASS instruction word.
///
/// Fails closed with [`ShaderError::UnknownOpcode`] on any unrecognized encoding.
pub fn decode_instruction(offset: u32, raw: u64) -> Result<MaxwellInsn, ShaderError> {
    let top16 = u16::try_from(raw >> 48).unwrap_or(0);
    for &(mask, value, opcode) in OPCODE_TABLE {
        if (top16 & mask) == value {
            return Ok(MaxwellInsn {
                offset,
                raw,
                opcode,
                pred: MaxwellPredicate::from_insn(raw),
            });
        }
    }
    Err(ShaderError::UnknownOpcode { offset, word: raw })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_recognizes_all_table_entries_and_predicates() {
        for &(mask, value, expected) in OPCODE_TABLE {
            // Set predicate to @!P3 (negated=true -> 8, index=3 -> 0xB << 16).
            let raw = (u64::from(value) << 48) | (0x0Bu64 << 16);
            let decoded = decode_instruction(0x08, raw).unwrap();
            assert_eq!(
                decoded.opcode, expected,
                "mask=0x{mask:04x} val=0x{value:04x}"
            );
            assert_eq!(
                decoded.pred,
                MaxwellPredicate {
                    index: 3,
                    negated: true
                }
            );
            assert!(!decoded.pred.is_always_true());
            assert!(!decoded.pred.is_always_false());
        }

        assert!(MaxwellPredicate::PT.is_always_true());
        assert!(
            MaxwellPredicate {
                index: 7,
                negated: true
            }
            .is_always_false()
        );
    }

    #[test]
    fn decode_rejects_unknown_opcode() {
        let bad = 0xFFFF_0000_0007_0000u64;
        assert_eq!(
            decode_instruction(0x10, bad),
            Err(ShaderError::UnknownOpcode {
                offset: 0x10,
                word: bad,
            })
        );
    }
}
