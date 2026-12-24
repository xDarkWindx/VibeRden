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
    /// Condition-code test of control-flow instructions (`bits [4:0]`, [`FLOW_TEST_T`] when none).
    pub flow_test: u8,
}

/// Condition-code test that always passes.
pub const FLOW_TEST_T: u8 = 0x0F;

impl MaxwellPredicate {
    /// Unconditional predicate (`@PT`).
    pub const PT: Self = Self {
        index: 7,
        negated: false,
        flow_test: FLOW_TEST_T,
    };

    /// Extracts the guard predicate from bits `[19:16]` of a 64-bit Maxwell SASS word.
    #[must_use]
    pub fn from_insn(raw: u64) -> Self {
        let field = u8::try_from((raw >> 16) & 0x0F).unwrap_or(7);
        Self {
            index: field & 0x07,
            negated: (field & 0x08) != 0,
            flow_test: FLOW_TEST_T,
        }
    }

    /// Adds the condition-code test a control-flow instruction carries in bits `[4:0]`.
    #[must_use]
    pub fn with_flow_test(self, raw: u64) -> Self {
        Self {
            flow_test: u8::try_from(raw & 0x1F).unwrap_or(FLOW_TEST_T),
            ..self
        }
    }

    /// True if the predicate is unconditionally true (`@PT`).
    #[must_use]
    pub const fn is_always_true(self) -> bool {
        self.index == 7 && !self.negated && self.flow_test == FLOW_TEST_T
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
    Cal,
    Jmp,
    Jcal,
    Brx,
    Jmx,
    Pexit,
    Plongjmp,
    Longjmp,
    Depbar,
    Ram,
    Sam,
    MovReg,
    MovCbuf,
    MovImm,
    Mov32i,
    Ldc,
    Ald,
    Ast,
    Al2p,
    Pixld,
    Isberd,
    Ipa,
    OutReg,
    OutCbuf,
    OutImm,
    S2r,
    Vote,
    VoteVtg,
    Shfl,
    FaddReg,
    FaddCbuf,
    FaddImm,
    Fadd32i,
    Fswzadd,
    Hadd2Reg,
    Hadd2Cbuf,
    Hadd2Imm,
    Hadd232i,
    Hmul2Reg,
    Hmul2Cbuf,
    Hmul2Imm,
    Hmul232i,
    Hfma2Reg,
    Hfma2Rc,
    Hfma2Cr,
    Hfma2Imm,
    Hfma232i,
    Hset2Reg,
    Hset2Cbuf,
    Hset2Imm,
    Hsetp2Reg,
    Hsetp2Cbuf,
    Hsetp2Imm,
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
    LeaHiReg,
    LeaHiCbuf,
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
    Cset,
    Csetp,
    Vmad,
    Vmnmx,
    Vsetp,
    DaddReg,
    DaddCbuf,
    DaddImm,
    DmulReg,
    DmulCbuf,
    DmulImm,
    DfmaReg,
    DfmaRc,
    DfmaCr,
    DfmaImm,
    DmnmxReg,
    DmnmxCbuf,
    DmnmxImm,
    DsetReg,
    DsetCbuf,
    DsetImm,
    DsetpReg,
    DsetpCbuf,
    DsetpImm,
    Tex,
    TexB,
    Texs,
    Tld,
    TldB,
    Tlds,
    Tld4,
    Tld4B,
    Tld4s,
    Txd,
    TxdB,
    Txq,
    TxqB,
    Tmml,
    TmmlB,
    Suld,
    Sust,
    Sured,
    Suatom,
    SuatomCas,
    Ldg,
    Stg,
    Atom,
    AtomCas,
    Red,
    Ldl,
    Stl,
    Lds,
    Sts,
    Atoms,
    AtomsCas,
    Bar,
    Membar,
}

impl MaxwellOpcode {
    /// Returns `true` for Maxwell `SM_53` opcodes that do not carry a guard predicate in bits
    /// `[19:16]` (`PBK`, `SSY`, `PCNT`, `PRET`, `PEXIT`, `PLONGJMP`, `CAL`, `JCAL` per
    /// `Vibeden control_flow.cpp:124-126, 333-339`).
    #[must_use]
    pub const fn is_unpredicated(self) -> bool {
        matches!(
            self,
            Self::Pbk
                | Self::Ssy
                | Self::Pcnt
                | Self::Pret
                | Self::Pexit
                | Self::Plongjmp
                | Self::Cal
                | Self::Jcal
        )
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
    (0xFFF8, 0xEFD0, MaxwellOpcode::Isberd),
    (0xFFF8, 0xEFD8, MaxwellOpcode::Ald),
    (0xFFF8, 0xEFF0, MaxwellOpcode::Ast),
    (0xFFF8, 0xEFA0, MaxwellOpcode::Al2p),
    (0xFFF8, 0xEFE8, MaxwellOpcode::Pixld),
    (0xFFF8, 0xF0F0, MaxwellOpcode::Depbar),
    (0xFFF8, 0xDF58, MaxwellOpcode::Tmml),
    (0xFFF8, 0xDF60, MaxwellOpcode::TmmlB),
    (0xFFF8, 0x5098, MaxwellOpcode::Cset),
    (0xFFF8, 0x50A0, MaxwellOpcode::Csetp),
    (0xFFF8, 0x50F0, MaxwellOpcode::Vsetp),
    (0xFFF8, 0x4C70, MaxwellOpcode::DaddCbuf),
    (0xFFF8, 0x5C70, MaxwellOpcode::DaddReg),
    (0xFFF8, 0x4C50, MaxwellOpcode::DmnmxCbuf),
    (0xFFF8, 0x5C50, MaxwellOpcode::DmnmxReg),
    (0xFFF8, 0x4C80, MaxwellOpcode::DmulCbuf),
    (0xFFF8, 0x5C80, MaxwellOpcode::DmulReg),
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
    (0xFFF8, 0x50D8, MaxwellOpcode::Vote),
    (0xFFF8, 0x50E0, MaxwellOpcode::VoteVtg),
    (0xFFF8, 0xEF10, MaxwellOpcode::Shfl),
    (0xFFF8, 0x4CA0, MaxwellOpcode::SelCbuf),
    (0xFFF8, 0x5CA0, MaxwellOpcode::SelReg),
    (0xFFF8, 0x50F8, MaxwellOpcode::Fswzadd),
    (0xFFF8, 0x5BD8, MaxwellOpcode::LeaHiReg),
    (0xFFF8, 0x5D00, MaxwellOpcode::Hfma2Reg),
    (0xFFF8, 0x5D08, MaxwellOpcode::Hmul2Reg),
    (0xFFF8, 0x5D10, MaxwellOpcode::Hadd2Reg),
    (0xFFF8, 0x5D18, MaxwellOpcode::Hset2Reg),
    (0xFFF8, 0x5D20, MaxwellOpcode::Hsetp2Reg),
    (0xFFF8, 0x5BF8, MaxwellOpcode::ShfLReg),
    (0xFFF8, 0x5CF8, MaxwellOpcode::ShfRReg),
    (0xFFF8, 0x4C48, MaxwellOpcode::ShlCbuf),
    (0xFFF8, 0x5C48, MaxwellOpcode::ShlReg),
    (0xFFF8, 0x4C28, MaxwellOpcode::ShrCbuf),
    (0xFFF8, 0x5C28, MaxwellOpcode::ShrReg),
    (0xFFF8, 0xF0F8, MaxwellOpcode::Sync),
    (0xFFF8, 0xDF48, MaxwellOpcode::Txq),
    (0xFFF8, 0xDF50, MaxwellOpcode::TxqB),
    (0xFFF8, 0xEED0, MaxwellOpcode::Ldg),
    (0xFFF8, 0xEED8, MaxwellOpcode::Stg),
    (0xFFF8, 0xEBF8, MaxwellOpcode::Red),
    (0xFFF8, 0xEF40, MaxwellOpcode::Ldl),
    (0xFFF8, 0xEF48, MaxwellOpcode::Lds),
    (0xFFF8, 0xEF50, MaxwellOpcode::Stl),
    (0xFFF8, 0xEF58, MaxwellOpcode::Sts),
    (0xFFF8, 0xEF98, MaxwellOpcode::Membar),
    (0xFFF8, 0xF0A8, MaxwellOpcode::Bar),
    (0xFFF8, 0xFBE0, MaxwellOpcode::OutReg),
    (0xFFF8, 0xEBE0, MaxwellOpcode::OutCbuf),
    // 12-bit prefix masks (bits 63..52)
    (0xFFF0, 0xEEF0, MaxwellOpcode::AtomCas),
    (0xFFF0, 0xE200, MaxwellOpcode::Jmx),
    (0xFFF0, 0xE210, MaxwellOpcode::Jmp),
    (0xFFF0, 0xE220, MaxwellOpcode::Jcal),
    (0xFFF0, 0xE230, MaxwellOpcode::Pexit),
    (0xFFF0, 0xE240, MaxwellOpcode::Bra),
    (0xFFF0, 0xE250, MaxwellOpcode::Brx),
    (0xFFF0, 0xE260, MaxwellOpcode::Cal),
    (0xFFF0, 0xE270, MaxwellOpcode::Pret),
    (0xFFF0, 0xE280, MaxwellOpcode::Plongjmp),
    (0xFFF0, 0xE290, MaxwellOpcode::Ssy),
    (0xFFF0, 0xE2A0, MaxwellOpcode::Pbk),
    (0xFFF0, 0xE2B0, MaxwellOpcode::Pcnt),
    (0xFFF0, 0xE300, MaxwellOpcode::Exit),
    (0xFFF0, 0xE310, MaxwellOpcode::Longjmp),
    (0xFFF0, 0xE320, MaxwellOpcode::Ret),
    (0xFFF0, 0xE330, MaxwellOpcode::Kil),
    (0xFFF0, 0xE340, MaxwellOpcode::Brk),
    (0xFFF0, 0xE350, MaxwellOpcode::Cont),
    (0xFFF0, 0xE370, MaxwellOpcode::Sam),
    (0xFFF0, 0xE380, MaxwellOpcode::Ram),
    (0xFFF0, 0x4B70, MaxwellOpcode::DfmaCr),
    (0xFFF0, 0x5370, MaxwellOpcode::DfmaRc),
    (0xFFF0, 0x5B70, MaxwellOpcode::DfmaReg),
    (0xFFF0, 0x4B80, MaxwellOpcode::DsetpCbuf),
    (0xFFF0, 0x5B80, MaxwellOpcode::DsetpReg),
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
    (0xFEF8, 0xF6E0, MaxwellOpcode::OutImm),
    (0xFEF8, 0x3840, MaxwellOpcode::LopImm),
    (0xFEF8, 0x3898, MaxwellOpcode::MovImm),
    (0xFEF8, 0x38E8, MaxwellOpcode::P2rImm),
    (0xFEF8, 0x3808, MaxwellOpcode::PopcImm),
    (0xFEF8, 0x38F0, MaxwellOpcode::R2pImm),
    (0xFEF8, 0x3850, MaxwellOpcode::DmnmxImm),
    (0xFEF8, 0x3870, MaxwellOpcode::DaddImm),
    (0xFEF8, 0x3880, MaxwellOpcode::DmulImm),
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
    (0xFEF0, 0x3670, MaxwellOpcode::DfmaImm),
    (0xFEF0, 0x3680, MaxwellOpcode::DsetpImm),
    (0xFEF0, 0x36C0, MaxwellOpcode::PrmtImm),
    // 10-bit / 9-bit / 8-bit / 7-bit / 6-bit / 5-bit masks
    (0xFFE0, 0xEB00, MaxwellOpcode::Suld),
    (0xFFE0, 0xEB20, MaxwellOpcode::Sust),
    (0xFFE0, 0xEB40, MaxwellOpcode::Sured),
    (0xFFC0, 0xDE00, MaxwellOpcode::Txd),
    (0xFFC0, 0xDE40, MaxwellOpcode::TxdB),
    (0xFFC0, 0xDE80, MaxwellOpcode::TexB),
    (0xFFC0, 0xDEC0, MaxwellOpcode::Tld4B),
    (0xFF40, 0xDF00, MaxwellOpcode::Tld4s),
    (0xFFC0, 0x5B00, MaxwellOpcode::XmadReg),
    (0xFEC0, 0x3600, MaxwellOpcode::XmadImm),
    (0xFF80, 0xEA00, MaxwellOpcode::Suatom),
    (0xFF80, 0xEA80, MaxwellOpcode::SuatomCas),
    (0xFF80, 0x4900, MaxwellOpcode::DsetCbuf),
    (0xFF80, 0x4980, MaxwellOpcode::FfmaCr),
    (0xFF80, 0x5180, MaxwellOpcode::FfmaRc),
    (0xFF80, 0x5900, MaxwellOpcode::DsetReg),
    (0xFF80, 0x5980, MaxwellOpcode::FfmaReg),
    (0xFF80, 0x4A00, MaxwellOpcode::ImadCr),
    (0xFF80, 0x5200, MaxwellOpcode::ImadRc),
    (0xFF80, 0x5A00, MaxwellOpcode::ImadReg),
    (0xFF80, 0x5100, MaxwellOpcode::XmadRc),
    (0xFE80, 0x3200, MaxwellOpcode::DsetImm),
    (0xFE80, 0x3280, MaxwellOpcode::FfmaImm),
    (0xFE80, 0x3400, MaxwellOpcode::ImadImm),
    (0xFE80, 0x7800, MaxwellOpcode::Hmul2Imm),
    (0xFE80, 0x7880, MaxwellOpcode::Hmul2Cbuf),
    (0xFE80, 0x7A00, MaxwellOpcode::Hadd2Imm),
    (0xFE80, 0x7A80, MaxwellOpcode::Hadd2Cbuf),
    (0xFE80, 0x7C00, MaxwellOpcode::Hset2Imm),
    (0xFE80, 0x7C80, MaxwellOpcode::Hset2Cbuf),
    (0xFE80, 0x7E00, MaxwellOpcode::Hsetp2Imm),
    (0xFE80, 0x7E80, MaxwellOpcode::Hsetp2Cbuf),
    (0xFF00, 0x1E00, MaxwellOpcode::Fmul32i),
    (0xFF00, 0x1F00, MaxwellOpcode::Imul32i),
    (0xFF00, 0x4800, MaxwellOpcode::FsetCbuf),
    (0xFF00, 0x5800, MaxwellOpcode::FsetReg),
    (0xFF00, 0xE000, MaxwellOpcode::Ipa),
    (0xFF00, 0xDC00, MaxwellOpcode::Tld),
    (0xFF00, 0xDD00, MaxwellOpcode::TldB),
    (0xFF00, 0xED00, MaxwellOpcode::Atom),
    (0xFF00, 0xEC00, MaxwellOpcode::Atoms),
    (0xFF00, 0x5F00, MaxwellOpcode::Vmad),
    (0xFE00, 0x3A00, MaxwellOpcode::Vmnmx),
    (0xFE00, 0x3000, MaxwellOpcode::FsetImm),
    (0xFE00, 0x1C00, MaxwellOpcode::Iadd32i),
    (0xFE00, 0x0200, MaxwellOpcode::Lop3Cbuf),
    (0xFE00, 0x4E00, MaxwellOpcode::XmadCr),
    (0xFE00, 0x2800, MaxwellOpcode::Hfma232i),
    (0xFE00, 0x2A00, MaxwellOpcode::Hmul232i),
    (0xFE00, 0x2C00, MaxwellOpcode::Hadd232i),
    (0xFC00, 0x0800, MaxwellOpcode::Fadd32i),
    (0xFC00, 0x0C00, MaxwellOpcode::Ffma32i),
    (0xFC00, 0x1400, MaxwellOpcode::Iscadd32i),
    (0xFC00, 0x1800, MaxwellOpcode::LeaHiCbuf),
    (0xFC00, 0x0400, MaxwellOpcode::Lop32i),
    (0xFC00, 0x3C00, MaxwellOpcode::Lop3Imm),
    (0xFC00, 0xC800, MaxwellOpcode::Tld4),
    (0xF600, 0xD000, MaxwellOpcode::Texs),
    (0xF600, 0xD200, MaxwellOpcode::Tlds),
    (0xF800, 0xC000, MaxwellOpcode::Tex),
    (0xF880, 0x7000, MaxwellOpcode::Hfma2Imm),
    (0xF880, 0x7080, MaxwellOpcode::Hfma2Cr),
    (0xF880, 0x6080, MaxwellOpcode::Hfma2Rc),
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

/// Maxwell `SM_53` global memory load/store element width (`LDG`/`STG` bits `[50:48]`).
///
/// Verified against `Vibeden/src/shader_recompiler/frontend/maxwell/translate/impl/load_store_memory.cpp:11-30`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GlobalMemSize {
    U8,
    S8,
    U16,
    S16,
    B32,
    B64,
    B128,
    U128,
}

impl GlobalMemSize {
    pub(super) const fn bytes(self) -> u32 {
        match self {
            Self::U8 | Self::S8 => 1,
            Self::U16 | Self::S16 => 2,
            Self::B32 => 4,
            Self::B64 => 8,
            Self::B128 | Self::U128 => 16,
        }
    }
}

/// Maxwell `SM_53` global memory load cache operator (`LDG` bits `[47:46]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GlobalLoadCache {
    Ca,
    Cg,
    Ci,
    Cv,
}

/// Maxwell `SM_53` global memory store cache operator (`STG` bits `[47:46]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GlobalStoreCache {
    Wb,
    Cg,
    Cs,
    Wt,
}

/// Decoded Maxwell `SM_53` global memory address operand (`LDG`/`STG`/`ATOM`/`RED`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GlobalMemAddr {
    /// Base address register (`0..=255`; `255` = `RZ`, meaning absolute unsigned offset).
    pub addr_reg: u8,
    /// Byte offset (signed when `addr_reg != 255`, unsigned absolute when `addr_reg == 255`).
    pub offset: i64,
    /// True when `.E` is set (64-bit address from aligned register pair `[addr_reg:addr_reg+1]`).
    pub extended_64: bool,
}

/// Decoded Maxwell `LDG` instruction fields (`load_store_memory.cpp:48-134`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LdgDesc {
    pub dest_reg: u8,
    pub addr: GlobalMemAddr,
    pub cache: GlobalLoadCache,
    pub size: GlobalMemSize,
}

/// Decoded Maxwell `STG` instruction fields (`load_store_memory.cpp:48-181`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StgDesc {
    pub data_reg: u8,
    pub addr: GlobalMemAddr,
    pub cache: GlobalStoreCache,
    pub size: GlobalMemSize,
}

/// Maxwell `SM_53` global atomic operation (`ATOM`/`ATOM.CAS`/`RED`).
///
/// Verified against `Vibeden/src/shader_recompiler/frontend/maxwell/translate/impl/atomic_operations_global_memory.cpp:13-24`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GlobalAtomOp {
    Add,
    Min,
    Max,
    Inc,
    Dec,
    And,
    Or,
    Xor,
    Exch,
    SafeAdd,
    Cas,
}

/// Maxwell `SM_53` global atomic data type/size (`atomic_operations_global_memory.cpp:26-33`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GlobalAtomSize {
    U32,
    S32,
    U64,
    F32,
    F16x2,
    S64,
}

/// Decoded Maxwell `ATOM` / `ATOM.CAS` / `RED` instruction fields.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GlobalAtomDesc {
    /// Destination register (`255` / `RZ` for `RED`).
    pub dest_reg: u8,
    /// Operand register (`[27:20]` for `ATOM`/`ATOM.CAS`; `[7:0]` for `RED`).
    pub operand_reg: u8,
    pub addr: GlobalMemAddr,
    pub size: GlobalAtomSize,
    pub op: GlobalAtomOp,
    /// True for `ATOM`/`ATOM.CAS` (writes previous value to `dest_reg`), false for `RED`.
    pub writes_dest: bool,
}

/// Maxwell `SM_53` `TEXS` result precision (bit 59).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TexsPrecision {
    F16,
    F32,
}

/// Maxwell `SM_53` `TEXS` texture target (`texture_fetch_swizzled.cpp:78-155`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TexsTarget {
    Color1D,
    Color2D,
    ColorArray2D,
    Color3D,
    ColorCube,
}

/// Maxwell `SM_53` `TEXS` LOD selection mode (`texture_fetch_swizzled.cpp:78-155`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TexsLodMode {
    Implicit,
    Zero,
    Explicit,
}

/// Decoded Maxwell `TEXS` instruction fields (`texture_fetch_swizzled.cpp:11-172`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TexsDesc {
    pub precision: TexsPrecision,
    pub target: TexsTarget,
    pub lod_mode: TexsLodMode,
    pub depth_compare: bool,
    pub nodep: bool,
    pub dest_reg_a: u8,
    pub dest_reg_b: u8,
    pub src_reg_a: u8,
    pub src_reg_b: u8,
    pub cbuf_byte_offset: u32,
    pub component_mask: u8,
}

pub(crate) const TEXS_RG_LUT: [u8; 8] = [0x1, 0x2, 0x4, 0x8, 0x3, 0x9, 0xA, 0xC];
pub(crate) const TEXS_RGBA_LUT: [u8; 5] = [0x7, 0xB, 0xD, 0xE, 0xF];

fn reg_u8(raw: u64, shift: u32) -> u8 {
    u8::try_from((raw >> shift) & 0xFF).unwrap_or(0)
}

fn decode_ldst_addr(raw: u64) -> GlobalMemAddr {
    let addr_reg = reg_u8(raw, 8);
    let raw_off = u32::try_from((raw >> 20) & 0x00FF_FFFF).unwrap_or(0);
    let offset = if addr_reg == 255 {
        i64::from(raw_off)
    } else {
        i64::from((raw_off << 8).cast_signed() >> 8)
    };
    GlobalMemAddr {
        addr_reg,
        offset,
        extended_64: ((raw >> 45) & 1) != 0,
    }
}

fn decode_atom_addr(raw: u64) -> GlobalMemAddr {
    let addr_reg = reg_u8(raw, 8);
    let raw_off = u32::try_from((raw >> 28) & 0x000F_FFFF).unwrap_or(0);
    let offset = if addr_reg == 255 {
        i64::from(raw_off)
    } else {
        i64::from((raw_off << 12).cast_signed() >> 12)
    };
    GlobalMemAddr {
        addr_reg,
        offset,
        extended_64: ((raw >> 48) & 1) != 0,
    }
}

/// Decodes a Maxwell `SM_53` `LDG` instruction word into typed fields.
#[must_use]
pub fn decode_ldg(raw: u64) -> LdgDesc {
    let cache = match (raw >> 46) & 3 {
        0 => GlobalLoadCache::Ca,
        1 => GlobalLoadCache::Cg,
        2 => GlobalLoadCache::Ci,
        _ => GlobalLoadCache::Cv,
    };
    let size = match (raw >> 48) & 7 {
        0 => GlobalMemSize::U8,
        1 => GlobalMemSize::S8,
        2 => GlobalMemSize::U16,
        3 => GlobalMemSize::S16,
        4 => GlobalMemSize::B32,
        5 => GlobalMemSize::B64,
        6 => GlobalMemSize::B128,
        _ => GlobalMemSize::U128,
    };
    LdgDesc {
        dest_reg: reg_u8(raw, 0),
        addr: decode_ldst_addr(raw),
        cache,
        size,
    }
}

/// Decodes a Maxwell `SM_53` `STG` instruction word into typed fields.
///
/// Fails closed on reserved store size encoding `7`.
pub fn decode_stg(raw: u64, offset: u32) -> Result<StgDesc, ShaderError> {
    let cache = match (raw >> 46) & 3 {
        0 => GlobalStoreCache::Wb,
        1 => GlobalStoreCache::Cg,
        2 => GlobalStoreCache::Cs,
        _ => GlobalStoreCache::Wt,
    };
    let size = match (raw >> 48) & 7 {
        0 => GlobalMemSize::U8,
        1 => GlobalMemSize::S8,
        2 => GlobalMemSize::U16,
        3 => GlobalMemSize::S16,
        4 => GlobalMemSize::B32,
        5 => GlobalMemSize::B64,
        6 => GlobalMemSize::B128,
        _ => {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "invalid STG store size encoding",
            });
        }
    };
    Ok(StgDesc {
        data_reg: reg_u8(raw, 0),
        addr: decode_ldst_addr(raw),
        cache,
        size,
    })
}

fn decode_atom_size(bits: u64, offset: u32) -> Result<GlobalAtomSize, ShaderError> {
    match bits & 7 {
        0 => Ok(GlobalAtomSize::U32),
        1 => Ok(GlobalAtomSize::S32),
        2 => Ok(GlobalAtomSize::U64),
        3 => Ok(GlobalAtomSize::F32),
        4 => Ok(GlobalAtomSize::F16x2),
        5 => Ok(GlobalAtomSize::S64),
        _ => Err(ShaderError::UnsupportedFeature {
            offset,
            detail: "invalid global atomic size encoding",
        }),
    }
}

fn decode_atom_op(bits: u64, offset: u32) -> Result<GlobalAtomOp, ShaderError> {
    match bits {
        0 => Ok(GlobalAtomOp::Add),
        1 => Ok(GlobalAtomOp::Min),
        2 => Ok(GlobalAtomOp::Max),
        3 => Ok(GlobalAtomOp::Inc),
        4 => Ok(GlobalAtomOp::Dec),
        5 => Ok(GlobalAtomOp::And),
        6 => Ok(GlobalAtomOp::Or),
        7 => Ok(GlobalAtomOp::Xor),
        8 => Ok(GlobalAtomOp::Exch),
        9 => Ok(GlobalAtomOp::SafeAdd),
        _ => Err(ShaderError::UnsupportedFeature {
            offset,
            detail: "invalid global atomic operation encoding",
        }),
    }
}

/// Decodes a Maxwell `SM_53` `ATOM`, `ATOM.CAS`, or `RED` instruction word into typed fields.
pub fn decode_global_atom(
    opcode: MaxwellOpcode,
    raw: u64,
    offset: u32,
) -> Result<GlobalAtomDesc, ShaderError> {
    let addr = decode_atom_addr(raw);
    match opcode {
        MaxwellOpcode::Atom => Ok(GlobalAtomDesc {
            dest_reg: reg_u8(raw, 0),
            operand_reg: reg_u8(raw, 20),
            addr,
            size: decode_atom_size((raw >> 49) & 7, offset)?,
            op: decode_atom_op((raw >> 52) & 0x0F, offset)?,
            writes_dest: true,
        }),
        MaxwellOpcode::AtomCas => Ok(GlobalAtomDesc {
            dest_reg: reg_u8(raw, 0),
            operand_reg: reg_u8(raw, 20),
            addr,
            size: decode_atom_size((raw >> 49) & 7, offset)?,
            op: GlobalAtomOp::Cas,
            writes_dest: true,
        }),
        MaxwellOpcode::Red => Ok(GlobalAtomDesc {
            dest_reg: 255,
            operand_reg: reg_u8(raw, 0),
            addr,
            size: decode_atom_size((raw >> 20) & 7, offset)?,
            op: decode_atom_op((raw >> 23) & 7, offset)?,
            writes_dest: false,
        }),
        _ => Err(ShaderError::UnsupportedFeature {
            offset,
            detail: "opcode is not a global atomic instruction",
        }),
    }
}

/// Decodes a Maxwell `SM_53` `TEXS` instruction word into strongly typed target/LOD/precision fields.
pub fn decode_texs(raw: u64, offset: u32) -> Result<TexsDesc, ShaderError> {
    let precision = if ((raw >> 59) & 1) != 0 {
        TexsPrecision::F32
    } else {
        TexsPrecision::F16
    };
    let (target, lod_mode, depth_compare) = match (raw >> 53) & 0x0F {
        0 => (TexsTarget::Color1D, TexsLodMode::Zero, false),
        1 => (TexsTarget::Color2D, TexsLodMode::Implicit, false),
        2 => (TexsTarget::Color2D, TexsLodMode::Zero, false),
        3 => (TexsTarget::Color2D, TexsLodMode::Explicit, false),
        4 => (TexsTarget::Color2D, TexsLodMode::Implicit, true),
        5 => (TexsTarget::Color2D, TexsLodMode::Explicit, true),
        6 => (TexsTarget::Color2D, TexsLodMode::Zero, true),
        7 => (TexsTarget::ColorArray2D, TexsLodMode::Implicit, false),
        8 => (TexsTarget::ColorArray2D, TexsLodMode::Zero, false),
        9 => (TexsTarget::ColorArray2D, TexsLodMode::Zero, true),
        10 => (TexsTarget::Color3D, TexsLodMode::Implicit, false),
        11 => (TexsTarget::Color3D, TexsLodMode::Zero, false),
        12 => (TexsTarget::ColorCube, TexsLodMode::Implicit, false),
        13 => (TexsTarget::ColorCube, TexsLodMode::Explicit, false),
        _ => {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "invalid TEXS target/LOD encoding",
            });
        }
    };
    let dest_reg_a = reg_u8(raw, 0);
    let dest_reg_b = reg_u8(raw, 28);
    let swizzle = usize::try_from((raw >> 50) & 7).unwrap_or(0);
    let component_mask = if dest_reg_b == 255 {
        TEXS_RG_LUT.get(swizzle).copied()
    } else {
        TEXS_RGBA_LUT.get(swizzle).copied()
    }
    .ok_or(ShaderError::UnsupportedFeature {
        offset,
        detail: "invalid TEXS swizzle encoding",
    })?;
    let cbuf_byte_offset = u32::try_from((raw >> 36) & 0x1FFF)
        .unwrap_or(0)
        .saturating_mul(4);
    Ok(TexsDesc {
        precision,
        target,
        lod_mode,
        depth_compare,
        nodep: ((raw >> 49) & 1) != 0,
        dest_reg_a,
        dest_reg_b,
        src_reg_a: reg_u8(raw, 8),
        src_reg_b: reg_u8(raw, 20),
        cbuf_byte_offset,
        component_mask,
    })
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
                    negated: true,
                    flow_test: super::FLOW_TEST_T,
                }
            );
            assert!(!decoded.pred.is_always_true());
            assert!(!decoded.pred.is_always_false());
        }

        assert!(MaxwellPredicate::PT.is_always_true());
        assert!(
            MaxwellPredicate {
                index: 7,
                negated: true,
                flow_test: super::FLOW_TEST_T,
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

    #[test]
    fn decode_amberlith_stencil_red_opcodes() {
        // Exact amberlith stencil opcodes:
        // 0xebf9000000070002 -> @PT RED.E.ADD.U32 [R0], R2
        // 0xebf9000040070002 -> @PT RED.E.ADD.U32 [R0 + 0x4], R2
        let w0 = 0xebf9_0000_0007_0002u64;
        let i0 = decode_instruction(0x08, w0).unwrap();
        assert_eq!(i0.opcode, MaxwellOpcode::Red);
        assert_eq!(i0.pred, MaxwellPredicate::PT);
        let d0 = decode_global_atom(i0.opcode, w0, 0x08).unwrap();
        assert_eq!(
            d0,
            GlobalAtomDesc {
                dest_reg: 255,
                operand_reg: 2,
                addr: GlobalMemAddr {
                    addr_reg: 0,
                    offset: 0,
                    extended_64: true,
                },
                size: GlobalAtomSize::U32,
                op: GlobalAtomOp::Add,
                writes_dest: false,
            }
        );

        let w1 = 0xebf9_0000_4007_0002u64;
        let i1 = decode_instruction(0x10, w1).unwrap();
        assert_eq!(i1.opcode, MaxwellOpcode::Red);
        assert_eq!(i1.pred, MaxwellPredicate::PT);
        let d1 = decode_global_atom(i1.opcode, w1, 0x10).unwrap();
        assert_eq!(
            d1,
            GlobalAtomDesc {
                dest_reg: 255,
                operand_reg: 2,
                addr: GlobalMemAddr {
                    addr_reg: 0,
                    offset: 4,
                    extended_64: true,
                },
                size: GlobalAtomSize::U32,
                op: GlobalAtomOp::Add,
                writes_dest: false,
            }
        );
    }

    #[test]
    fn decode_ldg_and_stg_fields_and_fail_closed() {
        let sizes = [
            GlobalMemSize::U8,
            GlobalMemSize::S8,
            GlobalMemSize::U16,
            GlobalMemSize::S16,
            GlobalMemSize::B32,
            GlobalMemSize::B64,
            GlobalMemSize::B128,
            GlobalMemSize::U128,
        ];
        let load_caches = [
            GlobalLoadCache::Ca,
            GlobalLoadCache::Cg,
            GlobalLoadCache::Ci,
            GlobalLoadCache::Cv,
        ];
        let store_caches = [
            GlobalStoreCache::Wb,
            GlobalStoreCache::Cg,
            GlobalStoreCache::Cs,
            GlobalStoreCache::Wt,
        ];
        for (sz_idx, &expected_sz) in sizes.iter().enumerate() {
            let cache_idx = sz_idx & 3;
            let raw_ldg = (0xEED0u64 << 48)
                | ((sz_idx as u64) << 48)
                | ((cache_idx as u64) << 46)
                | (1u64 << 45) // .E
                | (0xFF_FFF0u64 << 20) // -16 signed 24-bit
                | (7u64 << 16)
                | (4u64 << 8) // addr_reg = R4
                | 9u64; // dest_reg = R9
            let insn = decode_instruction(0x08, raw_ldg).unwrap();
            assert_eq!(insn.opcode, MaxwellOpcode::Ldg);
            let d = decode_ldg(raw_ldg);
            assert_eq!(d.dest_reg, 9);
            assert_eq!(d.addr.addr_reg, 4);
            assert_eq!(d.addr.offset, -16);
            assert!(d.addr.extended_64);
            assert_eq!(d.cache, load_caches[cache_idx]);
            assert_eq!(d.size, expected_sz);
        }

        // LDG with addr_reg = RZ (255) and .E = 0 uses unsigned 24-bit absolute offset.
        let ldg_rz = (0xEED4u64 << 48) | (0x80_0004u64 << 20) | (7u64 << 16) | (255u64 << 8) | 3;
        let d_rz = decode_ldg(ldg_rz);
        assert_eq!(d_rz.addr.addr_reg, 255);
        assert_eq!(d_rz.addr.offset, 0x80_0004);
        assert!(!d_rz.addr.extended_64);

        // STG valid sizes 0..=6 and caches 0..=3, plus invalid size 7 fail-closed.
        for (sz_idx, &expected_sz) in sizes[..7].iter().enumerate() {
            let cache_idx = sz_idx & 3;
            let raw_stg = (0xEED8u64 << 48)
                | ((sz_idx as u64) << 48)
                | ((cache_idx as u64) << 46)
                | (0x10u64 << 20)
                | (7u64 << 16)
                | (6u64 << 8)
                | 5u64;
            let insn = decode_instruction(0x08, raw_stg).unwrap();
            assert_eq!(insn.opcode, MaxwellOpcode::Stg);
            let d = decode_stg(raw_stg, 0x08).unwrap();
            assert_eq!(d.data_reg, 5);
            assert_eq!(d.addr.addr_reg, 6);
            assert_eq!(d.addr.offset, 0x10);
            assert!(!d.addr.extended_64);
            assert_eq!(d.cache, store_caches[cache_idx]);
            assert_eq!(d.size, expected_sz);
        }
        let bad_stg = (0xEEDFu64 << 48) | (7u64 << 16);
        assert!(matches!(
            decode_stg(bad_stg, 0x18),
            Err(ShaderError::UnsupportedFeature { offset: 0x18, .. })
        ));
    }

    #[test]
    fn decode_global_atom_variants_and_fail_closed() {
        let atom_ops = [
            GlobalAtomOp::Add,
            GlobalAtomOp::Min,
            GlobalAtomOp::Max,
            GlobalAtomOp::Inc,
            GlobalAtomOp::Dec,
            GlobalAtomOp::And,
            GlobalAtomOp::Or,
            GlobalAtomOp::Xor,
            GlobalAtomOp::Exch,
            GlobalAtomOp::SafeAdd,
        ];
        let atom_sizes = [
            GlobalAtomSize::U32,
            GlobalAtomSize::S32,
            GlobalAtomSize::U64,
            GlobalAtomSize::F32,
            GlobalAtomSize::F16x2,
            GlobalAtomSize::S64,
        ];
        for (op_idx, &expected_op) in atom_ops.iter().enumerate() {
            let sz_idx = op_idx % atom_sizes.len();
            let raw = (0xED00u64 << 48)
                | ((op_idx as u64) << 52)
                | ((sz_idx as u64) << 49)
                | (0xF_FFFCu64 << 28) // -4 signed 20-bit
                | (11u64 << 20) // operand_reg = R11
                | (7u64 << 16)
                | (8u64 << 8) // addr_reg = R8
                | 3u64; // dest_reg = R3
            let insn = decode_instruction(0x08, raw).unwrap();
            assert_eq!(insn.opcode, MaxwellOpcode::Atom);
            let d = decode_global_atom(insn.opcode, raw, 0x08).unwrap();
            assert_eq!(d.dest_reg, 3);
            assert_eq!(d.operand_reg, 11);
            assert_eq!(d.addr.addr_reg, 8);
            assert_eq!(d.addr.offset, -4);
            assert!(!d.addr.extended_64);
            assert_eq!(d.size, atom_sizes[sz_idx]);
            assert_eq!(d.op, expected_op);
            assert!(d.writes_dest);
        }

        // ATOM.CAS with RZ (255) uses unsigned 20-bit absolute offset and .E=1.
        let raw_cas = (0xEEF1u64 << 48)
            | (1u64 << 49) // S32
            | (0x8_000Cu64 << 28)
            | (6u64 << 20)
            | (7u64 << 16)
            | (255u64 << 8)
            | 4u64;
        let cas_insn = decode_instruction(0x10, raw_cas).unwrap();
        assert_eq!(cas_insn.opcode, MaxwellOpcode::AtomCas);
        let cas_d = decode_global_atom(cas_insn.opcode, raw_cas, 0x10).unwrap();
        assert_eq!(cas_d.dest_reg, 4);
        assert_eq!(cas_d.operand_reg, 6);
        assert_eq!(cas_d.addr.addr_reg, 255);
        assert_eq!(cas_d.addr.offset, 0x8_000C);
        assert!(cas_d.addr.extended_64);
        assert_eq!(cas_d.size, GlobalAtomSize::S32);
        assert_eq!(cas_d.op, GlobalAtomOp::Cas);
        assert!(cas_d.writes_dest);

        // RED ops 0..=7 and sizes 0..=5.
        for (op_idx, &expected_op) in atom_ops[..8].iter().enumerate() {
            let sz_idx = op_idx % atom_sizes.len();
            let raw_red = (0xEBF8u64 << 48)
                | ((op_idx as u64) << 23)
                | ((sz_idx as u64) << 20)
                | (7u64 << 16)
                | (2u64 << 8)
                | 5u64;
            let d = decode_global_atom(MaxwellOpcode::Red, raw_red, 0x18).unwrap();
            assert_eq!(d.dest_reg, 255);
            assert_eq!(d.operand_reg, 5);
            assert_eq!(d.size, atom_sizes[sz_idx]);
            assert_eq!(d.op, expected_op);
            assert!(!d.writes_dest);
        }

        // Fail-closed: invalid ATOM op (10), invalid size (6, 7), and non-atomic opcode.
        assert!(matches!(
            decode_global_atom(MaxwellOpcode::Atom, (0xEDA0u64 << 48) | (7u64 << 16), 0x20),
            Err(ShaderError::UnsupportedFeature { offset: 0x20, .. })
        ));
        assert!(matches!(
            decode_global_atom(MaxwellOpcode::Atom, (0xED0Cu64 << 48) | (7u64 << 16), 0x28),
            Err(ShaderError::UnsupportedFeature { offset: 0x28, .. })
        ));
        assert!(matches!(
            decode_global_atom(MaxwellOpcode::Red, (0xEBF8u64 << 48) | (7u64 << 20), 0x30),
            Err(ShaderError::UnsupportedFeature { offset: 0x30, .. })
        ));
        assert!(matches!(
            decode_global_atom(MaxwellOpcode::Nop, 0x50B0u64 << 48, 0x38),
            Err(ShaderError::UnsupportedFeature { offset: 0x38, .. })
        ));
    }

    #[test]
    fn decode_texs_all_modes_swizzles_and_fail_closed() {
        let expected_modes = [
            (TexsTarget::Color1D, TexsLodMode::Zero, false),
            (TexsTarget::Color2D, TexsLodMode::Implicit, false),
            (TexsTarget::Color2D, TexsLodMode::Zero, false),
            (TexsTarget::Color2D, TexsLodMode::Explicit, false),
            (TexsTarget::Color2D, TexsLodMode::Implicit, true),
            (TexsTarget::Color2D, TexsLodMode::Explicit, true),
            (TexsTarget::Color2D, TexsLodMode::Zero, true),
            (TexsTarget::ColorArray2D, TexsLodMode::Implicit, false),
            (TexsTarget::ColorArray2D, TexsLodMode::Zero, false),
            (TexsTarget::ColorArray2D, TexsLodMode::Zero, true),
            (TexsTarget::Color3D, TexsLodMode::Implicit, false),
            (TexsTarget::Color3D, TexsLodMode::Zero, false),
            (TexsTarget::ColorCube, TexsLodMode::Implicit, false),
            (TexsTarget::ColorCube, TexsLodMode::Explicit, false),
        ];
        for (enc, &(target, lod_mode, dc)) in expected_modes.iter().enumerate() {
            let f32_bit = (enc & 1) as u64;
            let nodep_bit = ((enc >> 1) & 1) as u64;
            let swiz = (enc % 8) as u64;
            let raw = (0xD000u64 << 48)
                | (f32_bit << 59)
                | ((enc as u64) << 53)
                | (swiz << 50)
                | (nodep_bit << 49)
                | (10u64 << 36) // cbuf_byte_offset = 40
                | (255u64 << 28) // dest_reg_b = RZ -> RG LUT
                | (4u64 << 20) // src_reg_b = R4
                | (7u64 << 16)
                | (2u64 << 8) // src_reg_a = R2
                | 6u64; // dest_reg_a = R6
            let insn = decode_instruction(0x08, raw).unwrap();
            assert_eq!(insn.opcode, MaxwellOpcode::Texs);
            let d = decode_texs(raw, 0x08).unwrap();
            assert_eq!(
                d.precision,
                if f32_bit != 0 {
                    TexsPrecision::F32
                } else {
                    TexsPrecision::F16
                }
            );
            assert_eq!(d.target, target);
            assert_eq!(d.lod_mode, lod_mode);
            assert_eq!(d.depth_compare, dc);
            assert_eq!(d.nodep, nodep_bit != 0);
            assert_eq!(d.dest_reg_a, 6);
            assert_eq!(d.dest_reg_b, 255);
            assert_eq!(d.src_reg_a, 2);
            assert_eq!(d.src_reg_b, 4);
            assert_eq!(d.cbuf_byte_offset, 40);
            assert_eq!(d.component_mask, TEXS_RG_LUT[enc % 8]);
        }

        // RGBA LUT (dest_reg_b != 255): swizzle 4 -> 0xF; swizzle 5 -> fail closed.
        let rgba_ok = (0xD800u64 << 48) | (1u64 << 53) | (4u64 << 50) | (8u64 << 28) | (7u64 << 16);
        let d_rgba = decode_texs(rgba_ok, 0x10).unwrap();
        assert_eq!(d_rgba.dest_reg_b, 8);
        assert_eq!(d_rgba.component_mask, 0xF);
        let rgba_bad =
            (0xD800u64 << 48) | (1u64 << 53) | (5u64 << 50) | (8u64 << 28) | (7u64 << 16);
        assert!(matches!(
            decode_texs(rgba_bad, 0x18),
            Err(ShaderError::UnsupportedFeature { offset: 0x18, .. })
        ));

        // Illegal TEXS encodings 14 and 15 fail closed.
        for bad_enc in [14u64, 15u64] {
            let bad = (0xD800u64 << 48) | (bad_enc << 53) | (255u64 << 28) | (7u64 << 16);
            assert!(matches!(
                decode_texs(bad, 0x20),
                Err(ShaderError::UnsupportedFeature { offset: 0x20, .. })
            ));
        }
    }

    #[test]
    fn decode_rejects_stp_and_unverified_ee_encodings() {
        // STP (0xEEA0..=0xEEA7) and unmodeled 0xEE** encodings must fail closed as UnknownOpcode.
        for top16 in [0xEE00u64, 0xEEA0, 0xEEA4, 0xEEA7] {
            let raw = (top16 << 48) | (7u64 << 16);
            assert!(matches!(
                decode_instruction(0x08, raw),
                Err(ShaderError::UnknownOpcode { offset: 0x08, word }) if word == raw
            ));
        }
    }

    #[test]
    fn decode_switch1_missing_opcodes_bit_exact() {
        let cases: &[(u64, MaxwellOpcode)] = &[
            (0xF0F0, MaxwellOpcode::Depbar),
            (0xDF58, MaxwellOpcode::Tmml),
            (0xDF60, MaxwellOpcode::TmmlB),
            (0xEFA0, MaxwellOpcode::Al2p),
            (0xEFE8, MaxwellOpcode::Pixld),
            (0x5098, MaxwellOpcode::Cset),
            (0x50A0, MaxwellOpcode::Csetp),
            (0xEB40, MaxwellOpcode::Sured),
            (0x5F00, MaxwellOpcode::Vmad),
            (0x3A00, MaxwellOpcode::Vmnmx),
            (0x50F0, MaxwellOpcode::Vsetp),
            (0xE380, MaxwellOpcode::Ram),
            (0xE370, MaxwellOpcode::Sam),
            (0xE260, MaxwellOpcode::Cal),
            (0xE210, MaxwellOpcode::Jmp),
            (0xE220, MaxwellOpcode::Jcal),
            (0xE250, MaxwellOpcode::Brx),
            (0xE200, MaxwellOpcode::Jmx),
            (0xE230, MaxwellOpcode::Pexit),
            (0xE280, MaxwellOpcode::Plongjmp),
            (0xE310, MaxwellOpcode::Longjmp),
            (0x5C70, MaxwellOpcode::DaddReg),
            (0x4C70, MaxwellOpcode::DaddCbuf),
            (0x3870, MaxwellOpcode::DaddImm),
            (0x5C80, MaxwellOpcode::DmulReg),
            (0x4C80, MaxwellOpcode::DmulCbuf),
            (0x3880, MaxwellOpcode::DmulImm),
            (0x5B70, MaxwellOpcode::DfmaReg),
            (0x5370, MaxwellOpcode::DfmaRc),
            (0x4B70, MaxwellOpcode::DfmaCr),
            (0x3670, MaxwellOpcode::DfmaImm),
            (0x5C50, MaxwellOpcode::DmnmxReg),
            (0x4C50, MaxwellOpcode::DmnmxCbuf),
            (0x3850, MaxwellOpcode::DmnmxImm),
            (0x5900, MaxwellOpcode::DsetReg),
            (0x4900, MaxwellOpcode::DsetCbuf),
            (0x3200, MaxwellOpcode::DsetImm),
            (0x5B80, MaxwellOpcode::DsetpReg),
            (0x4B80, MaxwellOpcode::DsetpCbuf),
            (0x3680, MaxwellOpcode::DsetpImm),
        ];
        for &(top16, expected) in cases {
            let insn = decode_instruction(0x08, (top16 << 48) | (7u64 << 16)).unwrap();
            assert_eq!(insn.opcode, expected, "top16=0x{top16:04X}");
        }
    }
}
