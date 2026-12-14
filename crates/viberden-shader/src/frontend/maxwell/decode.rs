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

/// Supported Maxwell `SM_53` SASS opcodes (Stage 1 + Stage 2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MaxwellOpcode {
    Nop,
    Exit,
    Kil,
    Bra,
    Pbk,
    Ssy,
    Pcnt,
    Pret,
    Brk,
    Cont,
    Sync,
    Ret,
    MovReg,
    MovCbuf,
    MovImm,
    Mov32i,
    Ldc,
    Ald,
    Ast,
    Ipa,
    S2r,
    FaddReg,
    FaddCbuf,
    FaddImm,
    Fadd32i,
    FmulReg,
    FmulCbuf,
    FmulImm,
    Fmul32i,
    FfmaReg,
    FfmaCr,
    FfmaRc,
    FfmaImm,
    Ffma32i,
    RroReg,
    RroCbuf,
    Mufu,
    FmnmxReg,
    FmnmxCbuf,
    FmnmxImm,
    ImnmxReg,
    ImnmxCbuf,
    ImnmxImm,
    IaddReg,
    IaddCbuf,
    IaddImm,
    Iadd32i,
    Iadd3Reg,
    Iadd3Cbuf,
    Iadd3Imm,
    IscaddReg,
    IscaddCbuf,
    IscaddImm,
    Iscadd32i,
    LeaLoReg,
    LeaLoCbuf,
    LeaLoImm,
    ImulReg,
    ImulCbuf,
    ImulImm,
    Imul32i,
    ImadReg,
    ImadRc,
    ImadCr,
    ImadImm,
    XmadReg,
    XmadCr,
    XmadRc,
    XmadImm,
    ShlReg,
    ShlCbuf,
    ShlImm,
    ShrReg,
    ShrCbuf,
    ShrImm,
    ShfLReg,
    ShfLImm,
    ShfRReg,
    ShfRImm,
    BfeReg,
    BfeCbuf,
    BfeImm,
    BfiReg,
    BfiCr,
    BfiRc,
    BfiImm,
    FloReg,
    FloCbuf,
    FloImm,
    PopcReg,
    PopcCbuf,
    PopcImm,
    PrmtReg,
    PrmtRc,
    PrmtCr,
    PrmtImm,
    P2rImm,
    R2pReg,
    R2pCbuf,
    R2pImm,
    I2fReg,
    I2fCbuf,
    I2fImm,
    F2iReg,
    F2iCbuf,
    F2iImm,
    F2fReg,
    F2fCbuf,
    F2fImm,
    I2iReg,
    I2iCbuf,
    I2iImm,
    LopReg,
    LopCbuf,
    LopImm,
    Lop32i,
    Lop3Reg,
    Lop3Cbuf,
    Lop3Imm,
    SelReg,
    SelCbuf,
    SelImm,
    FsetpReg,
    FsetpCbuf,
    FsetpImm,
    FsetReg,
    FsetCbuf,
    FsetImm,
    FcmpReg,
    FcmpRc,
    FcmpCr,
    FcmpImm,
    IsetpReg,
    IsetpCbuf,
    IsetpImm,
    IsetReg,
    IsetCbuf,
    IsetImm,
    IcmpReg,
    IcmpRc,
    IcmpCr,
    IcmpImm,
    Pset,
    Psetp,
    Tex,
    TexB,
    Texs,
    Tld,
    TldB,
    Tlds,
    Txd,
    TxdB,
    Txq,
    TxqB,
}

impl MaxwellOpcode {
    /// Returns `true` for Maxwell `SM_53` opcodes that do not carry a guard predicate in bits
    /// `[19:16]` (`PBK`, `SSY`, `PCNT` per `Vibeden control_flow.cpp:333-339`).
    #[must_use]
    pub const fn is_unpredicated(self) -> bool {
        matches!(self, Self::Pbk | Self::Ssy | Self::Pcnt | Self::Pret)
    }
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
    (0xFFF8, 0x4C00, MaxwellOpcode::BfeCbuf),
    (0xFFF8, 0x5C00, MaxwellOpcode::BfeReg),
    (0xFFF8, 0x4BF0, MaxwellOpcode::BfiCr),
    (0xFFF8, 0x53F0, MaxwellOpcode::BfiRc),
    (0xFFF8, 0x5BF0, MaxwellOpcode::BfiReg),
    (0xFFF8, 0x4CA8, MaxwellOpcode::F2fCbuf),
    (0xFFF8, 0x5CA8, MaxwellOpcode::F2fReg),
    (0xFFF8, 0x4CB0, MaxwellOpcode::F2iCbuf),
    (0xFFF8, 0x5CB0, MaxwellOpcode::F2iReg),
    (0xFFF8, 0x4C58, MaxwellOpcode::FaddCbuf),
    (0xFFF8, 0x5C58, MaxwellOpcode::FaddReg),
    (0xFFF8, 0x4C30, MaxwellOpcode::FloCbuf),
    (0xFFF8, 0x5C30, MaxwellOpcode::FloReg),
    (0xFFF8, 0x4C60, MaxwellOpcode::FmnmxCbuf),
    (0xFFF8, 0x5C60, MaxwellOpcode::FmnmxReg),
    (0xFFF8, 0x4C68, MaxwellOpcode::FmulCbuf),
    (0xFFF8, 0x5C68, MaxwellOpcode::FmulReg),
    (0xFFF8, 0x4CB8, MaxwellOpcode::I2fCbuf),
    (0xFFF8, 0x5CB8, MaxwellOpcode::I2fReg),
    (0xFFF8, 0x4CE0, MaxwellOpcode::I2iCbuf),
    (0xFFF8, 0x5CE0, MaxwellOpcode::I2iReg),
    (0xFFF8, 0x4C10, MaxwellOpcode::IaddCbuf),
    (0xFFF8, 0x5C10, MaxwellOpcode::IaddReg),
    (0xFFF8, 0x4C20, MaxwellOpcode::ImnmxCbuf),
    (0xFFF8, 0x5C20, MaxwellOpcode::ImnmxReg),
    (0xFFF8, 0x4C38, MaxwellOpcode::ImulCbuf),
    (0xFFF8, 0x5C38, MaxwellOpcode::ImulReg),
    (0xFFF8, 0x4C18, MaxwellOpcode::IscaddCbuf),
    (0xFFF8, 0x5C18, MaxwellOpcode::IscaddReg),
    (0xFFF8, 0xEF90, MaxwellOpcode::Ldc),
    (0xFFF8, 0x5BD0, MaxwellOpcode::LeaLoReg),
    (0xFFF8, 0x5BE0, MaxwellOpcode::Lop3Reg),
    (0xFFF8, 0x4C40, MaxwellOpcode::LopCbuf),
    (0xFFF8, 0x5C40, MaxwellOpcode::LopReg),
    (0xFFF8, 0x4C98, MaxwellOpcode::MovCbuf),
    (0xFFF8, 0x5C98, MaxwellOpcode::MovReg),
    (0xFFF8, 0x5080, MaxwellOpcode::Mufu),
    (0xFFF8, 0x50B0, MaxwellOpcode::Nop),
    (0xFFF8, 0x4C08, MaxwellOpcode::PopcCbuf),
    (0xFFF8, 0x5C08, MaxwellOpcode::PopcReg),
    (0xFFF8, 0x5088, MaxwellOpcode::Pset),
    (0xFFF8, 0x5090, MaxwellOpcode::Psetp),
    (0xFFF8, 0x4CF0, MaxwellOpcode::R2pCbuf),
    (0xFFF8, 0x5CF0, MaxwellOpcode::R2pReg),
    (0xFFF8, 0x4C90, MaxwellOpcode::RroCbuf),
    (0xFFF8, 0x5C90, MaxwellOpcode::RroReg),
    (0xFFF8, 0xF0C8, MaxwellOpcode::S2r),
    (0xFFF8, 0x4CA0, MaxwellOpcode::SelCbuf),
    (0xFFF8, 0x5CA0, MaxwellOpcode::SelReg),
    (0xFFF8, 0x5BF8, MaxwellOpcode::ShfLReg),
    (0xFFF8, 0x5CF8, MaxwellOpcode::ShfRReg),
    (0xFFF8, 0x4C48, MaxwellOpcode::ShlCbuf),
    (0xFFF8, 0x5C48, MaxwellOpcode::ShlReg),
    (0xFFF8, 0x4C28, MaxwellOpcode::ShrCbuf),
    (0xFFF8, 0x5C28, MaxwellOpcode::ShrReg),
    (0xFFF8, 0xF0F8, MaxwellOpcode::Sync),
    (0xFFF8, 0xDF48, MaxwellOpcode::Txq),
    (0xFFF8, 0xDF50, MaxwellOpcode::TxqB),
    // 12-bit prefix masks (bits 63..52)
    (0xFFF0, 0xE240, MaxwellOpcode::Bra),
    (0xFFF0, 0xE270, MaxwellOpcode::Pret),
    (0xFFF0, 0xE290, MaxwellOpcode::Ssy),
    (0xFFF0, 0xE2A0, MaxwellOpcode::Pbk),
    (0xFFF0, 0xE2B0, MaxwellOpcode::Pcnt),
    (0xFFF0, 0xE300, MaxwellOpcode::Exit),
    (0xFFF0, 0xE320, MaxwellOpcode::Ret),
    (0xFFF0, 0xE330, MaxwellOpcode::Kil),
    (0xFFF0, 0xE340, MaxwellOpcode::Brk),
    (0xFFF0, 0xE350, MaxwellOpcode::Cont),
    (0xFFF0, 0x0100, MaxwellOpcode::Mov32i),
    (0xFFF0, 0x4BA0, MaxwellOpcode::FcmpCr),
    (0xFFF0, 0x53A0, MaxwellOpcode::FcmpRc),
    (0xFFF0, 0x5BA0, MaxwellOpcode::FcmpReg),
    (0xFFF0, 0x4BB0, MaxwellOpcode::FsetpCbuf),
    (0xFFF0, 0x5BB0, MaxwellOpcode::FsetpReg),
    (0xFFF0, 0x4CC0, MaxwellOpcode::Iadd3Cbuf),
    (0xFFF0, 0x5CC0, MaxwellOpcode::Iadd3Reg),
    (0xFFF0, 0x4B40, MaxwellOpcode::IcmpCr),
    (0xFFF0, 0x5340, MaxwellOpcode::IcmpRc),
    (0xFFF0, 0x5B40, MaxwellOpcode::IcmpReg),
    (0xFFF0, 0x4B50, MaxwellOpcode::IsetCbuf),
    (0xFFF0, 0x5B50, MaxwellOpcode::IsetReg),
    (0xFFF0, 0x4B60, MaxwellOpcode::IsetpCbuf),
    (0xFFF0, 0x5B60, MaxwellOpcode::IsetpReg),
    (0xFFF0, 0x4BD0, MaxwellOpcode::LeaLoCbuf),
    (0xFFF0, 0x4BC0, MaxwellOpcode::PrmtCr),
    (0xFFF0, 0x53C0, MaxwellOpcode::PrmtRc),
    (0xFFF0, 0x5BC0, MaxwellOpcode::PrmtReg),
    // 12-bit immediate masks with bit 56 (imm20 sign) wildcarded
    (0xFEF8, 0x3800, MaxwellOpcode::BfeImm),
    (0xFEF8, 0x36F0, MaxwellOpcode::BfiImm),
    (0xFEF8, 0x38A8, MaxwellOpcode::F2fImm),
    (0xFEF8, 0x38B0, MaxwellOpcode::F2iImm),
    (0xFEF8, 0x3858, MaxwellOpcode::FaddImm),
    (0xFEF8, 0x3830, MaxwellOpcode::FloImm),
    (0xFEF8, 0x3860, MaxwellOpcode::FmnmxImm),
    (0xFEF8, 0x3868, MaxwellOpcode::FmulImm),
    (0xFEF8, 0x38B8, MaxwellOpcode::I2fImm),
    (0xFEF8, 0x38E0, MaxwellOpcode::I2iImm),
    (0xFEF8, 0x3810, MaxwellOpcode::IaddImm),
    (0xFEF8, 0x3820, MaxwellOpcode::ImnmxImm),
    (0xFEF8, 0x3838, MaxwellOpcode::ImulImm),
    (0xFEF8, 0x3818, MaxwellOpcode::IscaddImm),
    (0xFEF8, 0x36D0, MaxwellOpcode::LeaLoImm),
    (0xFEF8, 0x3840, MaxwellOpcode::LopImm),
    (0xFEF8, 0x3898, MaxwellOpcode::MovImm),
    (0xFEF8, 0x38E8, MaxwellOpcode::P2rImm),
    (0xFEF8, 0x3808, MaxwellOpcode::PopcImm),
    (0xFEF8, 0x38F0, MaxwellOpcode::R2pImm),
    (0xFEF8, 0x38A0, MaxwellOpcode::SelImm),
    (0xFEF8, 0x36F8, MaxwellOpcode::ShfLImm),
    (0xFEF8, 0x38F8, MaxwellOpcode::ShfRImm),
    (0xFEF8, 0x3848, MaxwellOpcode::ShlImm),
    (0xFEF8, 0x3828, MaxwellOpcode::ShrImm),
    (0xFEF0, 0x36A0, MaxwellOpcode::FcmpImm),
    (0xFEF0, 0x36B0, MaxwellOpcode::FsetpImm),
    (0xFEF0, 0x38C0, MaxwellOpcode::Iadd3Imm),
    (0xFEF0, 0x3640, MaxwellOpcode::IcmpImm),
    (0xFEF0, 0x3650, MaxwellOpcode::IsetImm),
    (0xFEF0, 0x3660, MaxwellOpcode::IsetpImm),
    (0xFEF0, 0x36C0, MaxwellOpcode::PrmtImm),
    // 10-bit / 9-bit / 8-bit / 7-bit / 6-bit / 5-bit masks
    (0xFFC0, 0xDE00, MaxwellOpcode::Txd),
    (0xFFC0, 0xDE40, MaxwellOpcode::TxdB),
    (0xFFC0, 0xDE80, MaxwellOpcode::TexB),
    (0xFFC0, 0x5B00, MaxwellOpcode::XmadReg),
    (0xFEC0, 0x3600, MaxwellOpcode::XmadImm),
    (0xFF80, 0x4980, MaxwellOpcode::FfmaCr),
    (0xFF80, 0x5180, MaxwellOpcode::FfmaRc),
    (0xFF80, 0x5980, MaxwellOpcode::FfmaReg),
    (0xFF80, 0x4A00, MaxwellOpcode::ImadCr),
    (0xFF80, 0x5200, MaxwellOpcode::ImadRc),
    (0xFF80, 0x5A00, MaxwellOpcode::ImadReg),
    (0xFF80, 0x5100, MaxwellOpcode::XmadRc),
    (0xFE80, 0x3280, MaxwellOpcode::FfmaImm),
    (0xFE80, 0x3400, MaxwellOpcode::ImadImm),
    (0xFF00, 0x1E00, MaxwellOpcode::Fmul32i),
    (0xFF00, 0x1F00, MaxwellOpcode::Imul32i),
    (0xFF00, 0x4800, MaxwellOpcode::FsetCbuf),
    (0xFF00, 0x5800, MaxwellOpcode::FsetReg),
    (0xFF00, 0xE000, MaxwellOpcode::Ipa),
    (0xFF00, 0xDC00, MaxwellOpcode::Tld),
    (0xFF00, 0xDD00, MaxwellOpcode::TldB),
    (0xFE00, 0x3000, MaxwellOpcode::FsetImm),
    (0xFE00, 0x1C00, MaxwellOpcode::Iadd32i),
    (0xFE00, 0x0200, MaxwellOpcode::Lop3Cbuf),
    (0xFE00, 0x4E00, MaxwellOpcode::XmadCr),
    (0xFC00, 0x0800, MaxwellOpcode::Fadd32i),
    (0xFC00, 0x0C00, MaxwellOpcode::Ffma32i),
    (0xFC00, 0x1400, MaxwellOpcode::Iscadd32i),
    (0xFC00, 0x0400, MaxwellOpcode::Lop32i),
    (0xFC00, 0x3C00, MaxwellOpcode::Lop3Imm),
    (0xF600, 0xD000, MaxwellOpcode::Texs),
    (0xF600, 0xD200, MaxwellOpcode::Tlds),
    (0xF800, 0xC000, MaxwellOpcode::Tex),
];

/// Decodes a single 64-bit Maxwell `SM_53` SASS instruction word.
///
/// Fails closed with [`ShaderError::UnknownOpcode`] on any unrecognized encoding.
pub fn decode_instruction(offset: u32, raw: u64) -> Result<MaxwellInsn, ShaderError> {
    let top16 = u16::try_from(raw >> 48).unwrap_or(0);
    for &(mask, value, opcode) in OPCODE_TABLE {
        if (top16 & mask) == value {
            let pred = if opcode.is_unpredicated() {
                MaxwellPredicate::PT
            } else {
                MaxwellPredicate::from_insn(raw)
            };
            return Ok(MaxwellInsn {
                offset,
                raw,
                opcode,
                pred,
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
            if expected.is_unpredicated() {
                for pbits in [0x0u64, 0xBu64, 0xFu64] {
                    let raw = (u64::from(value) << 48) | (pbits << 16);
                    let decoded = decode_instruction(0x08, raw).unwrap();
                    assert_eq!(
                        decoded.opcode, expected,
                        "mask=0x{mask:04x} val=0x{value:04x}"
                    );
                    assert_eq!(decoded.pred, MaxwellPredicate::PT);
                }
                continue;
            }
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
