//! Decoding and execution of A64 integer Load/Store instructions (single, literal, pair, prefetch).

use viberden_types::addr::GuestVAddr;
use viberden_types::cpu::{CpuEnv, CpuMemoryFault};

use crate::core::{ExecStep, InterpA64};
use crate::decode::{DecodeOutcome, DecodedInst, low_u8, sign_extend};

/// Access width for single-register integer Load/Store instructions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MemWidth {
    B,
    H,
    W,
    X,
}

/// Operation kind for single-register integer Load/Store instructions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SingleOp {
    Store(MemWidth),
    LoadUnsigned(MemWidth),
    LoadSigned8 { dest_64: bool },
    LoadSigned16 { dest_64: bool },
    LoadSigned32,
}

/// Register-offset index extension for `LDR`/`STR` (register).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RegOffsetExtend {
    Uxtw,
    Sxtw,
    /// Full 64-bit index (`LSL` = `0b011` or `SXTX` = `0b111`).
    X64,
}

/// Addressing mode for single-register Load/Store instructions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AddrMode {
    Offset(i64),
    PreIndex(i64),
    PostIndex(i64),
    RegOffset {
        rm: u8,
        extend: RegOffsetExtend,
        shift: u32,
    },
}

/// Operation kind for integer Load/Store Pair instructions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PairOp {
    Store { is_64: bool },
    Load { is_64: bool, signed: bool },
}

/// Indexing mode for Load/Store Pair instructions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PairMode {
    Offset,
    PreIndex,
    PostIndex,
}

/// Decoded fields for integer Load/Store Pair instructions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PairArgs {
    pub(crate) op: PairOp,
    pub(crate) rt: u8,
    pub(crate) rt2: u8,
    pub(crate) rn: u8,
    pub(crate) offset: i64,
    pub(crate) mode: PairMode,
}

/// Access width for FP/SIMD Load/Store instructions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SimdWidth {
    B,
    H,
    S,
    D,
    Q,
}

/// Decoded A64 integer and FP/SIMD Load/Store instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LdStInst {
    Single {
        op: SingleOp,
        rt: u8,
        rn: u8,
        mode: AddrMode,
    },
    Literal {
        rt: u8,
        offset: i64,
        is_64: bool,
        signed: bool,
    },
    Pair(PairArgs),
    SimdSingle {
        width: SimdWidth,
        is_load: bool,
        rt: u8,
        rn: u8,
        mode: AddrMode,
    },
    SimdLiteral {
        width: SimdWidth,
        rt: u8,
        offset: i64,
    },
    SimdPair {
        width: SimdWidth,
        is_load: bool,
        rt: u8,
        rt2: u8,
        rn: u8,
        offset: i64,
        mode: PairMode,
    },
    SimdStruct {
        is_load: bool,
        is_q: bool,
        regs: u8,
        rt: u8,
        rn: u8,
        post_index_rm: Option<u8>,
    },
    PrefetchNop,
}

const fn low_u8_64(val: u64) -> u8 {
    let [b0, ..] = val.to_le_bytes();
    b0
}

const fn low_u16_64(val: u64) -> u16 {
    let [b0, b1, ..] = val.to_le_bytes();
    u16::from_le_bytes([b0, b1])
}

const fn low_u32_64(val: u64) -> u32 {
    let [b0, b1, b2, b3, ..] = val.to_le_bytes();
    u32::from_le_bytes([b0, b1, b2, b3])
}

fn sign_ext_u8(val: u8, dest_64: bool) -> u64 {
    let signed = i8::from_le_bytes([val]);
    if dest_64 {
        i64::from(signed).cast_unsigned()
    } else {
        u64::from(i32::from(signed).cast_unsigned())
    }
}

fn sign_ext_u16(val: u16, dest_64: bool) -> u64 {
    let signed = i16::from_le_bytes(val.to_le_bytes());
    if dest_64 {
        i64::from(signed).cast_unsigned()
    } else {
        u64::from(i32::from(signed).cast_unsigned())
    }
}

fn sign_ext_u32(val: u32) -> u64 {
    i64::from(i32::from_le_bytes(val.to_le_bytes())).cast_unsigned()
}

/// Decodes A64 Load/Store encodings (`op0` in `{0x4, 0x6, 0xC, 0xE}`, where bit 27 is always 1).
pub(crate) fn decode_ldst(op: u32) -> DecodeOutcome {
    match (op >> 28) & 0x3 {
        0b00 => decode_excl_or_simd_struct(op),
        0b01 => decode_literal(op),
        0b10 => decode_pair(op),
        _ => decode_single_or_atomic(op),
    }
}

const fn decode_excl_or_simd_struct(op: u32) -> DecodeOutcome {
    let is_simd = ((op >> 26) & 1) != 0;
    if !is_simd {
        // Load/store exclusive, ordered, CAS/CASP (bits[29:24] == 0b00_1000).
        if ((op >> 24) & 1) == 0 {
            return crate::exec_atomic::decode_exclusive_ordered(op);
        }
        return DecodeOutcome::Undefined;
    }
    if (op >> 31) != 0 {
        return DecodeOutcome::Undefined;
    }
    // Advanced SIMD load/store multiple structures: bits[29:23] == 0b001100.
    let is_no_off = (op & 0xBFBF_0000) == 0x0C00_0000;
    let is_post = (op & 0xBFA0_0000) == 0x0C80_0000;
    if is_no_off || is_post {
        let is_q = ((op >> 30) & 1) != 0;
        let is_load = ((op >> 22) & 1) != 0;
        let opcode = (op >> 12) & 0xF;
        let regs = match opcode {
            0b0111 => 1u8,
            0b1010 => 2,
            0b0110 => 3,
            0b0010 => 4,
            0b0000 | 0b0100 | 0b1000 => return DecodeOutcome::Unsupported, // LD2/LD3/LD4
            _ => return DecodeOutcome::Undefined,
        };
        let post_index_rm = if is_post {
            Some(low_u8((op >> 16) & 0x1F))
        } else {
            None
        };
        return DecodeOutcome::Decoded(DecodedInst::LdSt(LdStInst::SimdStruct {
            is_load,
            is_q,
            regs,
            rt: low_u8(op & 0x1F),
            rn: low_u8((op >> 5) & 0x1F),
            post_index_rm,
        }));
    }
    // Other valid SIMD single-structure encodings (bit[24] == 1).
    DecodeOutcome::Unsupported
}

fn decode_literal(op: u32) -> DecodeOutcome {
    if ((op >> 24) & 1) != 0 {
        return DecodeOutcome::Undefined;
    }
    let opc = (op >> 30) & 0x3;
    let is_simd = ((op >> 26) & 1) != 0;
    let offset = sign_extend((op >> 5) & 0x7_FFFF, 19).wrapping_shl(2);
    let rt = low_u8(op & 0x1F);
    if is_simd {
        let width = match opc {
            0b00 => SimdWidth::S,
            0b01 => SimdWidth::D,
            0b10 => SimdWidth::Q,
            _ => return DecodeOutcome::Undefined,
        };
        return DecodeOutcome::Decoded(DecodedInst::LdSt(LdStInst::SimdLiteral {
            width,
            rt,
            offset,
        }));
    }
    let inst = match opc {
        0b00 => LdStInst::Literal {
            rt,
            offset,
            is_64: false,
            signed: false,
        },
        0b01 => LdStInst::Literal {
            rt,
            offset,
            is_64: true,
            signed: false,
        },
        0b10 => LdStInst::Literal {
            rt,
            offset,
            is_64: true,
            signed: true,
        },
        _ => LdStInst::PrefetchNop,
    };
    DecodeOutcome::Decoded(DecodedInst::LdSt(inst))
}

fn decode_pair(op: u32) -> DecodeOutcome {
    let opc = (op >> 30) & 0x3;
    let is_simd = ((op >> 26) & 1) != 0;
    let mode_bits = (op >> 23) & 0x3;
    let is_load = ((op >> 22) & 1) != 0;
    let mode = match mode_bits {
        0b00 | 0b10 => PairMode::Offset,
        0b01 => PairMode::PostIndex,
        _ => PairMode::PreIndex,
    };
    let rt2 = low_u8((op >> 10) & 0x1F);
    let rn = low_u8((op >> 5) & 0x1F);
    let rt = low_u8(op & 0x1F);
    if is_simd {
        let (width, scale) = match opc {
            0b00 => (SimdWidth::S, 2u32),
            0b01 => (SimdWidth::D, 3u32),
            0b10 => (SimdWidth::Q, 4u32),
            _ => return DecodeOutcome::Undefined,
        };
        let offset = sign_extend((op >> 15) & 0x7F, 7).wrapping_shl(scale);
        return DecodeOutcome::Decoded(DecodedInst::LdSt(LdStInst::SimdPair {
            width,
            is_load,
            rt,
            rt2,
            rn,
            offset,
            mode,
        }));
    }
    let pair_op = match (opc, is_load, mode_bits == 0) {
        (0b00, false, _) => PairOp::Store { is_64: false },
        (0b00, true, _) => PairOp::Load {
            is_64: false,
            signed: false,
        },
        (0b01, true, false) => PairOp::Load {
            is_64: true,
            signed: true,
        },
        (0b10, false, _) => PairOp::Store { is_64: true },
        (0b10, true, _) => PairOp::Load {
            is_64: true,
            signed: false,
        },
        _ => return DecodeOutcome::Undefined,
    };
    let scale = if opc == 0b10 { 3u32 } else { 2u32 };
    let offset = sign_extend((op >> 15) & 0x7F, 7).wrapping_shl(scale);
    DecodeOutcome::Decoded(DecodedInst::LdSt(LdStInst::Pair(PairArgs {
        op: pair_op,
        rt,
        rt2,
        rn,
        offset,
        mode,
    })))
}

#[derive(Clone, Copy)]
enum SingleDecode {
    Op(SingleOp),
    Prefetch,
    Invalid,
}

const fn decode_single_op(size: u32, opc: u32, allow_prfm: bool) -> SingleDecode {
    let width = match size {
        0b00 => MemWidth::B,
        0b01 => MemWidth::H,
        0b10 => MemWidth::W,
        _ => MemWidth::X,
    };
    match (size, opc) {
        (_, 0b00) => SingleDecode::Op(SingleOp::Store(width)),
        (_, 0b01) => SingleDecode::Op(SingleOp::LoadUnsigned(width)),
        (0b00, 0b10) => SingleDecode::Op(SingleOp::LoadSigned8 { dest_64: true }),
        (0b00, 0b11) => SingleDecode::Op(SingleOp::LoadSigned8 { dest_64: false }),
        (0b01, 0b10) => SingleDecode::Op(SingleOp::LoadSigned16 { dest_64: true }),
        (0b01, 0b11) => SingleDecode::Op(SingleOp::LoadSigned16 { dest_64: false }),
        (0b10, 0b10) => SingleDecode::Op(SingleOp::LoadSigned32),
        (0b11, 0b10) if allow_prfm => SingleDecode::Prefetch,
        _ => SingleDecode::Invalid,
    }
}

const fn wrap_single(decoded: SingleDecode, rt: u8, rn: u8, mode: AddrMode) -> DecodeOutcome {
    match decoded {
        SingleDecode::Prefetch => DecodeOutcome::Decoded(DecodedInst::LdSt(LdStInst::PrefetchNop)),
        SingleDecode::Op(op) => {
            DecodeOutcome::Decoded(DecodedInst::LdSt(LdStInst::Single { op, rt, rn, mode }))
        }
        SingleDecode::Invalid => DecodeOutcome::Undefined,
    }
}

fn decode_single_or_atomic(op: u32) -> DecodeOutcome {
    let size = (op >> 30) & 0x3;
    let is_simd = ((op >> 26) & 1) != 0;
    let unsigned_imm = ((op >> 24) & 1) != 0;
    let opc = (op >> 22) & 0x3;

    if is_simd {
        return decode_single_simd(op, size, unsigned_imm, opc);
    }

    let rn = low_u8((op >> 5) & 0x1F);
    let rt = low_u8(op & 0x1F);

    if unsigned_imm {
        let offset = u64::from((op >> 10) & 0xFFF)
            .wrapping_shl(size)
            .cast_signed();
        return wrap_single(
            decode_single_op(size, opc, true),
            rt,
            rn,
            AddrMode::Offset(offset),
        );
    }

    let bit21 = (op >> 21) & 1;
    let op2 = (op >> 10) & 0x3;
    if bit21 == 0 {
        let imm9 = sign_extend((op >> 12) & 0x1FF, 9);
        return match op2 {
            0b00 => wrap_single(
                decode_single_op(size, opc, true),
                rt,
                rn,
                AddrMode::Offset(imm9),
            ),
            0b01 => wrap_single(
                decode_single_op(size, opc, false),
                rt,
                rn,
                AddrMode::PostIndex(imm9),
            ),
            0b11 => wrap_single(
                decode_single_op(size, opc, false),
                rt,
                rn,
                AddrMode::PreIndex(imm9),
            ),
            // Unprivileged LDTR/STTR
            _ => match decode_single_op(size, opc, false) {
                SingleDecode::Op(_) => DecodeOutcome::Unsupported,
                SingleDecode::Prefetch | SingleDecode::Invalid => DecodeOutcome::Undefined,
            },
        };
    }

    // bit21 == 1: LSE atomics (op2 == 0b00), Register offset (op2 == 0b10), PAuth LDRAA/LDRAB.
    match op2 {
        0b00 => crate::exec_atomic::decode_lse_mem(op),
        0b10 => decode_single_reg_offset(op, size, opc, rn, rt),
        _ => {
            // PAuth LDRAA (opc[1]=0) and LDRAB (opc[1]=1) both have size == 0b11.
            if size == 0b11 {
                DecodeOutcome::Unsupported
            } else {
                DecodeOutcome::Undefined
            }
        }
    }
}

const fn decode_single_reg_offset(op: u32, size: u32, opc: u32, rn: u8, rt: u8) -> DecodeOutcome {
    let extend = match (op >> 13) & 0x7 {
        0b010 => RegOffsetExtend::Uxtw,
        0b011 | 0b111 => RegOffsetExtend::X64,
        0b110 => RegOffsetExtend::Sxtw,
        _ => return DecodeOutcome::Undefined,
    };
    let shift = if ((op >> 12) & 1) != 0 { size } else { 0 };
    let rm = low_u8((op >> 16) & 0x1F);
    wrap_single(
        decode_single_op(size, opc, true),
        rt,
        rn,
        AddrMode::RegOffset { rm, extend, shift },
    )
}

fn decode_single_simd(op: u32, size: u32, unsigned_imm: bool, opc: u32) -> DecodeOutcome {
    let (width, scale) = match (size, opc & 0b10) {
        (0b00, 0) => (SimdWidth::B, 0u32),
        (0b01, 0) => (SimdWidth::H, 1u32),
        (0b10, 0) => (SimdWidth::S, 2u32),
        (0b11, 0) => (SimdWidth::D, 3u32),
        (0b00, _) => (SimdWidth::Q, 4u32),
        _ => return DecodeOutcome::Undefined,
    };
    let is_load = (opc & 1) != 0;
    let rn = low_u8((op >> 5) & 0x1F);
    let rt = low_u8(op & 0x1F);

    if unsigned_imm {
        let offset = u64::from((op >> 10) & 0xFFF)
            .wrapping_shl(scale)
            .cast_signed();
        return DecodeOutcome::Decoded(DecodedInst::LdSt(LdStInst::SimdSingle {
            width,
            is_load,
            rt,
            rn,
            mode: AddrMode::Offset(offset),
        }));
    }

    let bit21 = (op >> 21) & 1;
    let op2 = (op >> 10) & 0x3;
    if bit21 == 0 {
        let imm9 = sign_extend((op >> 12) & 0x1FF, 9);
        let mode = match op2 {
            0b00 => AddrMode::Offset(imm9),
            0b01 => AddrMode::PostIndex(imm9),
            0b11 => AddrMode::PreIndex(imm9),
            _ => return DecodeOutcome::Undefined,
        };
        return DecodeOutcome::Decoded(DecodedInst::LdSt(LdStInst::SimdSingle {
            width,
            is_load,
            rt,
            rn,
            mode,
        }));
    }

    if op2 != 0b10 {
        return DecodeOutcome::Undefined;
    }
    let extend = match (op >> 13) & 0x7 {
        0b010 => RegOffsetExtend::Uxtw,
        0b011 | 0b111 => RegOffsetExtend::X64,
        0b110 => RegOffsetExtend::Sxtw,
        _ => return DecodeOutcome::Undefined,
    };
    let shift = if ((op >> 12) & 1) != 0 { scale } else { 0 };
    let rm = low_u8((op >> 16) & 0x1F);
    DecodeOutcome::Decoded(DecodedInst::LdSt(LdStInst::SimdSingle {
        width,
        is_load,
        rt,
        rn,
        mode: AddrMode::RegOffset { rm, extend, shift },
    }))
}

/// Executes a decoded integer Load/Store instruction.
///
/// Faults are strictly precise: on `Err(fault)` neither destination registers nor writeback base
/// registers are mutated.
pub(crate) fn execute<E: CpuEnv>(
    core: &mut InterpA64,
    env: &mut E,
    pc: GuestVAddr,
    inst: LdStInst,
) -> Result<ExecStep, CpuMemoryFault> {
    let next_seq = GuestVAddr::new(pc.get().wrapping_add(4));
    match inst {
        LdStInst::Single { op, rt, rn, mode } => execute_single(core, env, op, rt, rn, mode)?,
        LdStInst::Literal {
            rt,
            offset,
            is_64,
            signed,
        } => {
            let addr = GuestVAddr::new(pc.get().wrapping_add_signed(offset));
            let val = if is_64 && !signed {
                env.read_u64(addr)?
            } else {
                let raw = env.read_u32(addr)?;
                if signed {
                    sign_ext_u32(raw)
                } else {
                    u64::from(raw)
                }
            };
            core.write_gpr_or_zr(rt, val);
        }
        LdStInst::Pair(args) => execute_pair(core, env, args)?,
        LdStInst::SimdSingle {
            width,
            is_load,
            rt,
            rn,
            mode,
        } => execute_simd_single(core, env, width, is_load, rt, rn, mode)?,
        LdStInst::SimdLiteral { width, rt, offset } => {
            let addr = GuestVAddr::new(pc.get().wrapping_add_signed(offset));
            let val = read_simd_width(env, addr, width)?;
            core.write_simd(rt, val);
        }
        LdStInst::SimdPair {
            width,
            is_load,
            rt,
            rt2,
            rn,
            offset,
            mode,
        } => execute_simd_pair(core, env, width, is_load, rt, rt2, rn, offset, mode)?,
        LdStInst::SimdStruct {
            is_load,
            is_q,
            regs,
            rt,
            rn,
            post_index_rm,
        } => execute_simd_struct(core, env, is_load, is_q, regs, rt, rn, post_index_rm)?,
        LdStInst::PrefetchNop => {}
    }
    Ok(ExecStep::NextPc(next_seq))
}

fn resolve_addr_mode(core: &InterpA64, rn: u8, mode: AddrMode) -> (GuestVAddr, Option<u64>) {
    let base = core.read_gpr_or_sp(rn);
    match mode {
        AddrMode::Offset(imm) => (GuestVAddr::new(base.wrapping_add_signed(imm)), None),
        AddrMode::PreIndex(imm) => {
            let wb = base.wrapping_add_signed(imm);
            (GuestVAddr::new(wb), Some(wb))
        }
        AddrMode::PostIndex(imm) => (GuestVAddr::new(base), Some(base.wrapping_add_signed(imm))),
        AddrMode::RegOffset { rm, extend, shift } => {
            let raw_rm = core.read_gpr_or_zr(rm);
            let ext = match extend {
                RegOffsetExtend::Uxtw => raw_rm & 0xFFFF_FFFF,
                RegOffsetExtend::Sxtw => sign_ext_u32(low_u32_64(raw_rm)),
                RegOffsetExtend::X64 => raw_rm,
            };
            (
                GuestVAddr::new(base.wrapping_add(ext.wrapping_shl(shift))),
                None,
            )
        }
    }
}

fn read_simd_width<E: CpuEnv>(
    env: &mut E,
    addr: GuestVAddr,
    width: SimdWidth,
) -> Result<u128, CpuMemoryFault> {
    Ok(match width {
        SimdWidth::B => u128::from(env.read_u8(addr)?),
        SimdWidth::H => u128::from(env.read_u16(addr)?),
        SimdWidth::S => u128::from(env.read_u32(addr)?),
        SimdWidth::D => u128::from(env.read_u64(addr)?),
        SimdWidth::Q => env.read_u128(addr)?,
    })
}

fn write_simd_width<E: CpuEnv>(
    env: &mut E,
    addr: GuestVAddr,
    width: SimdWidth,
    val: u128,
) -> Result<(), CpuMemoryFault> {
    let [b0, b1, b2, b3, b4, b5, b6, b7, ..] = val.to_le_bytes();
    match width {
        SimdWidth::B => env.write_u8(addr, b0),
        SimdWidth::H => env.write_u16(addr, u16::from_le_bytes([b0, b1])),
        SimdWidth::S => env.write_u32(addr, u32::from_le_bytes([b0, b1, b2, b3])),
        SimdWidth::D => env.write_u64(addr, u64::from_le_bytes([b0, b1, b2, b3, b4, b5, b6, b7])),
        SimdWidth::Q => env.write_u128(addr, val),
    }
}

fn execute_single<E: CpuEnv>(
    core: &mut InterpA64,
    env: &mut E,
    op: SingleOp,
    rt: u8,
    rn: u8,
    mode: AddrMode,
) -> Result<(), CpuMemoryFault> {
    let (addr, writeback) = resolve_addr_mode(core, rn, mode);

    match op {
        SingleOp::Store(width) => {
            let val = core.read_gpr_or_zr(rt);
            match width {
                MemWidth::B => env.write_u8(addr, low_u8_64(val))?,
                MemWidth::H => env.write_u16(addr, low_u16_64(val))?,
                MemWidth::W => env.write_u32(addr, low_u32_64(val))?,
                MemWidth::X => env.write_u64(addr, val)?,
            }
        }
        SingleOp::LoadUnsigned(width) => {
            let val = match width {
                MemWidth::B => u64::from(env.read_u8(addr)?),
                MemWidth::H => u64::from(env.read_u16(addr)?),
                MemWidth::W => u64::from(env.read_u32(addr)?),
                MemWidth::X => env.read_u64(addr)?,
            };
            core.write_gpr_or_zr(rt, val);
        }
        SingleOp::LoadSigned8 { dest_64 } => {
            let val = sign_ext_u8(env.read_u8(addr)?, dest_64);
            core.write_gpr_or_zr(rt, val);
        }
        SingleOp::LoadSigned16 { dest_64 } => {
            let val = sign_ext_u16(env.read_u16(addr)?, dest_64);
            core.write_gpr_or_zr(rt, val);
        }
        SingleOp::LoadSigned32 => {
            let val = sign_ext_u32(env.read_u32(addr)?);
            core.write_gpr_or_zr(rt, val);
        }
    }

    if let Some(wb) = writeback {
        core.write_gpr_or_sp(rn, wb);
    }
    Ok(())
}

fn execute_pair<E: CpuEnv>(
    core: &mut InterpA64,
    env: &mut E,
    args: PairArgs,
) -> Result<(), CpuMemoryFault> {
    let PairArgs {
        op,
        rt,
        rt2,
        rn,
        offset,
        mode,
    } = args;
    let base = core.read_gpr_or_sp(rn);
    let (addr1, writeback) = match mode {
        PairMode::Offset => (GuestVAddr::new(base.wrapping_add_signed(offset)), None),
        PairMode::PreIndex => {
            let wb = base.wrapping_add_signed(offset);
            (GuestVAddr::new(wb), Some(wb))
        }
        PairMode::PostIndex => (
            GuestVAddr::new(base),
            Some(base.wrapping_add_signed(offset)),
        ),
    };

    match op {
        PairOp::Store { is_64 } => {
            let v1 = core.read_gpr_or_zr(rt);
            let v2 = core.read_gpr_or_zr(rt2);
            if is_64 {
                let addr2 = GuestVAddr::new(addr1.get().wrapping_add(8));
                env.write_u64(addr1, v1)?;
                env.write_u64(addr2, v2)?;
            } else {
                let addr2 = GuestVAddr::new(addr1.get().wrapping_add(4));
                env.write_u32(addr1, low_u32_64(v1))?;
                env.write_u32(addr2, low_u32_64(v2))?;
            }
        }
        PairOp::Load { is_64, signed } => {
            let (v1, v2) = if is_64 && !signed {
                let addr2 = GuestVAddr::new(addr1.get().wrapping_add(8));
                let a = env.read_u64(addr1)?;
                let b = env.read_u64(addr2)?;
                (a, b)
            } else {
                let addr2 = GuestVAddr::new(addr1.get().wrapping_add(4));
                let a = env.read_u32(addr1)?;
                let b = env.read_u32(addr2)?;
                if signed {
                    (sign_ext_u32(a), sign_ext_u32(b))
                } else {
                    (u64::from(a), u64::from(b))
                }
            };
            core.write_gpr_or_zr(rt, v1);
            core.write_gpr_or_zr(rt2, v2);
        }
    }

    if let Some(wb) = writeback {
        core.write_gpr_or_sp(rn, wb);
    }
    Ok(())
}

fn execute_simd_single<E: CpuEnv>(
    core: &mut InterpA64,
    env: &mut E,
    width: SimdWidth,
    is_load: bool,
    rt: u8,
    rn: u8,
    mode: AddrMode,
) -> Result<(), CpuMemoryFault> {
    let (addr, writeback) = resolve_addr_mode(core, rn, mode);
    if is_load {
        let val = read_simd_width(env, addr, width)?;
        core.write_simd(rt, val);
    } else {
        let val = core.read_simd(rt);
        write_simd_width(env, addr, width, val)?;
    }
    if let Some(wb) = writeback {
        core.write_gpr_or_sp(rn, wb);
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "matches decoded SimdPair instruction fields directly"
)]
fn execute_simd_pair<E: CpuEnv>(
    core: &mut InterpA64,
    env: &mut E,
    width: SimdWidth,
    is_load: bool,
    rt: u8,
    rt2: u8,
    rn: u8,
    offset: i64,
    mode: PairMode,
) -> Result<(), CpuMemoryFault> {
    let base = core.read_gpr_or_sp(rn);
    let (addr1, writeback) = match mode {
        PairMode::Offset => (GuestVAddr::new(base.wrapping_add_signed(offset)), None),
        PairMode::PreIndex => {
            let wb = base.wrapping_add_signed(offset);
            (GuestVAddr::new(wb), Some(wb))
        }
        PairMode::PostIndex => (
            GuestVAddr::new(base),
            Some(base.wrapping_add_signed(offset)),
        ),
    };
    let stride = match width {
        SimdWidth::S => 4u64,
        SimdWidth::D => 8u64,
        _ => 16u64,
    };
    let addr2 = GuestVAddr::new(addr1.get().wrapping_add(stride));
    if is_load {
        let v1 = read_simd_width(env, addr1, width)?;
        let v2 = read_simd_width(env, addr2, width)?;
        core.write_simd(rt, v1);
        core.write_simd(rt2, v2);
    } else {
        let v1 = core.read_simd(rt);
        let v2 = core.read_simd(rt2);
        write_simd_width(env, addr1, width, v1)?;
        write_simd_width(env, addr2, width, v2)?;
    }
    if let Some(wb) = writeback {
        core.write_gpr_or_sp(rn, wb);
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "matches decoded SimdStruct instruction fields directly"
)]
fn execute_simd_struct<E: CpuEnv>(
    core: &mut InterpA64,
    env: &mut E,
    is_load: bool,
    is_q: bool,
    regs: u8,
    rt: u8,
    rn: u8,
    post_index_rm: Option<u8>,
) -> Result<(), CpuMemoryFault> {
    let base = core.read_gpr_or_sp(rn);
    let chunk: u64 = if is_q { 16 } else { 8 };
    let count = usize::from(regs);
    if is_load {
        let mut loaded = [0u128; 4];
        for (idx, slot) in loaded.iter_mut().take(count).enumerate() {
            let offset = u64::try_from(idx).unwrap_or(0).wrapping_mul(chunk);
            let addr = GuestVAddr::new(base.wrapping_add(offset));
            *slot = if is_q {
                env.read_u128(addr)?
            } else {
                u128::from(env.read_u64(addr)?)
            };
        }
        for (idx, &val) in loaded.iter().take(count).enumerate() {
            let reg = rt.wrapping_add(u8::try_from(idx).unwrap_or(0)) & 31;
            core.write_simd(reg, val);
        }
    } else {
        for idx in 0..count {
            let offset = u64::try_from(idx).unwrap_or(0).wrapping_mul(chunk);
            let addr = GuestVAddr::new(base.wrapping_add(offset));
            let reg = rt.wrapping_add(u8::try_from(idx).unwrap_or(0)) & 31;
            let val = core.read_simd(reg);
            if is_q {
                env.write_u128(addr, val)?;
            } else {
                write_simd_width(env, addr, SimdWidth::D, val)?;
            }
        }
    }
    if let Some(rm) = post_index_rm {
        let inc = if rm == 31 {
            u64::from(regs).wrapping_mul(chunk)
        } else {
            core.read_gpr_or_zr(rm)
        };
        core.write_gpr_or_sp(rn, base.wrapping_add(inc));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use viberden_types::addr::ByteLen;
    use viberden_types::cpu::{
        CpuContext, CpuCore, DataCacheOp, HaltReason, InstructionCacheOp, MemoryAccessKind,
        MemoryFaultKind,
    };

    use super::*;
    use crate::decode::decode_a64;

    const BASE_PC: GuestVAddr = GuestVAddr::new(0x0000_0008_0000_2000);
    const DATA_BASE: u64 = 0x0000_0008_0001_0000;

    struct MemEnv {
        code: HashMap<GuestVAddr, u32>,
        ram: HashMap<u64, u8>,
        fault_addr: Option<u64>,
        ticks: u64,
        mem_reads: u32,
        mem_writes: u32,
    }

    impl MemEnv {
        fn new() -> Self {
            Self {
                code: HashMap::new(),
                ram: HashMap::new(),
                fault_addr: None,
                ticks: 0,
                mem_reads: 0,
                mem_writes: 0,
            }
        }

        fn put_bytes(&mut self, addr: u64, bytes: &[u8]) {
            for (idx, &b) in bytes.iter().enumerate() {
                let off = u64::try_from(idx).unwrap_or(0);
                self.ram.insert(addr.wrapping_add(off), b);
            }
        }

        fn read_bytes<const N: usize>(
            &mut self,
            addr: GuestVAddr,
        ) -> Result<[u8; N], CpuMemoryFault> {
            self.mem_reads = self.mem_reads.saturating_add(1);
            let mut out = [0u8; N];
            for (idx, slot) in out.iter_mut().enumerate() {
                let off = u64::try_from(idx).unwrap_or(0);
                let byte_addr = addr.get().wrapping_add(off);
                if self.fault_addr == Some(byte_addr) {
                    return Err(CpuMemoryFault {
                        addr,
                        size: ByteLen::new(u64::try_from(N).unwrap_or(1)),
                        access: MemoryAccessKind::Read,
                        kind: MemoryFaultKind::Unmapped,
                    });
                }
                *slot = self.ram.get(&byte_addr).copied().unwrap_or(0);
            }
            Ok(out)
        }

        fn write_bytes<const N: usize>(
            &mut self,
            addr: GuestVAddr,
            bytes: [u8; N],
        ) -> Result<(), CpuMemoryFault> {
            self.mem_writes = self.mem_writes.saturating_add(1);
            for idx in 0..N {
                let off = u64::try_from(idx).unwrap_or(0);
                let byte_addr = addr.get().wrapping_add(off);
                if self.fault_addr == Some(byte_addr) {
                    return Err(CpuMemoryFault {
                        addr,
                        size: ByteLen::new(u64::try_from(N).unwrap_or(1)),
                        access: MemoryAccessKind::Write,
                        kind: MemoryFaultKind::PermissionDenied,
                    });
                }
            }
            for (idx, b) in bytes.into_iter().enumerate() {
                let off = u64::try_from(idx).unwrap_or(0);
                self.ram.insert(addr.get().wrapping_add(off), b);
            }
            Ok(())
        }
    }

    impl CpuEnv for MemEnv {
        fn read_code(&mut self, addr: GuestVAddr) -> Result<u32, CpuMemoryFault> {
            self.code.get(&addr).copied().ok_or(CpuMemoryFault {
                addr,
                size: ByteLen::new(4),
                access: MemoryAccessKind::Execute,
                kind: MemoryFaultKind::Unmapped,
            })
        }
        fn read_u8(&mut self, addr: GuestVAddr) -> Result<u8, CpuMemoryFault> {
            Ok(self.read_bytes::<1>(addr)?[0])
        }
        fn read_u16(&mut self, addr: GuestVAddr) -> Result<u16, CpuMemoryFault> {
            Ok(u16::from_le_bytes(self.read_bytes::<2>(addr)?))
        }
        fn read_u32(&mut self, addr: GuestVAddr) -> Result<u32, CpuMemoryFault> {
            Ok(u32::from_le_bytes(self.read_bytes::<4>(addr)?))
        }
        fn read_u64(&mut self, addr: GuestVAddr) -> Result<u64, CpuMemoryFault> {
            Ok(u64::from_le_bytes(self.read_bytes::<8>(addr)?))
        }
        fn read_u128(&mut self, addr: GuestVAddr) -> Result<u128, CpuMemoryFault> {
            Ok(u128::from_le_bytes(self.read_bytes::<16>(addr)?))
        }
        fn write_u8(&mut self, addr: GuestVAddr, value: u8) -> Result<(), CpuMemoryFault> {
            self.write_bytes(addr, [value])
        }
        fn write_u16(&mut self, addr: GuestVAddr, value: u16) -> Result<(), CpuMemoryFault> {
            self.write_bytes(addr, value.to_le_bytes())
        }
        fn write_u32(&mut self, addr: GuestVAddr, value: u32) -> Result<(), CpuMemoryFault> {
            self.write_bytes(addr, value.to_le_bytes())
        }
        fn write_u64(&mut self, addr: GuestVAddr, value: u64) -> Result<(), CpuMemoryFault> {
            self.write_bytes(addr, value.to_le_bytes())
        }
        fn write_u128(&mut self, addr: GuestVAddr, value: u128) -> Result<(), CpuMemoryFault> {
            self.write_bytes(addr, value.to_le_bytes())
        }
        fn read_exclusive_u8(&mut self, _addr: GuestVAddr) -> Result<u8, CpuMemoryFault> {
            Ok(0)
        }
        fn read_exclusive_u16(&mut self, _addr: GuestVAddr) -> Result<u16, CpuMemoryFault> {
            Ok(0)
        }
        fn read_exclusive_u32(&mut self, _addr: GuestVAddr) -> Result<u32, CpuMemoryFault> {
            Ok(0)
        }
        fn read_exclusive_u64(&mut self, _addr: GuestVAddr) -> Result<u64, CpuMemoryFault> {
            Ok(0)
        }
        fn read_exclusive_u128(&mut self, _addr: GuestVAddr) -> Result<u128, CpuMemoryFault> {
            Ok(0)
        }
        fn write_exclusive_u8(
            &mut self,
            addr: GuestVAddr,
            _value: u8,
            _expected: u8,
        ) -> Result<bool, CpuMemoryFault> {
            Err(CpuMemoryFault {
                addr,
                size: ByteLen::new(1),
                access: MemoryAccessKind::Write,
                kind: MemoryFaultKind::Unmapped,
            })
        }
        fn write_exclusive_u16(
            &mut self,
            addr: GuestVAddr,
            _value: u16,
            _expected: u16,
        ) -> Result<bool, CpuMemoryFault> {
            Err(CpuMemoryFault {
                addr,
                size: ByteLen::new(2),
                access: MemoryAccessKind::Write,
                kind: MemoryFaultKind::Unmapped,
            })
        }
        fn write_exclusive_u32(
            &mut self,
            addr: GuestVAddr,
            _value: u32,
            _expected: u32,
        ) -> Result<bool, CpuMemoryFault> {
            Err(CpuMemoryFault {
                addr,
                size: ByteLen::new(4),
                access: MemoryAccessKind::Write,
                kind: MemoryFaultKind::Unmapped,
            })
        }
        fn write_exclusive_u64(
            &mut self,
            addr: GuestVAddr,
            _value: u64,
            _expected: u64,
        ) -> Result<bool, CpuMemoryFault> {
            Err(CpuMemoryFault {
                addr,
                size: ByteLen::new(8),
                access: MemoryAccessKind::Write,
                kind: MemoryFaultKind::Unmapped,
            })
        }
        fn write_exclusive_u128(
            &mut self,
            addr: GuestVAddr,
            _value: u128,
            _expected: u128,
        ) -> Result<bool, CpuMemoryFault> {
            Err(CpuMemoryFault {
                addr,
                size: ByteLen::new(16),
                access: MemoryAccessKind::Write,
                kind: MemoryFaultKind::Unmapped,
            })
        }
        fn clear_exclusive(&mut self) {}
        fn data_cache_op(
            &mut self,
            _op: DataCacheOp,
            _addr: GuestVAddr,
        ) -> Result<(), CpuMemoryFault> {
            Ok(())
        }
        fn instruction_cache_op(&mut self, _op: InstructionCacheOp, _addr: GuestVAddr) {}
        fn add_ticks(&mut self, ticks: u64) {
            self.ticks = self.ticks.saturating_add(ticks);
        }
        fn ticks_remaining(&self) -> u64 {
            100
        }
        fn cntpct_el0(&self) -> u64 {
            0
        }
        fn cntfrq_el0(&self) -> u32 {
            19_200_000
        }
    }

    fn step_op(core: &mut InterpA64, env: &mut MemEnv, opcode: u32) -> HaltReason {
        let pc = core.ctx().pc;
        env.code.insert(pc, opcode);
        core.step(env)
    }

    const fn enc_uimm(size: u32, opc: u32, imm12: u32, rn: u8, rt: u8) -> u32 {
        (size << 30)
            | (0b11_1001 << 24)
            | (opc << 22)
            | ((imm12 & 0xFFF) << 10)
            | ((rn as u32 & 0x1F) << 5)
            | (rt as u32 & 0x1F)
    }

    const fn enc_simm(size: u32, opc: u32, imm9: i32, op2: u32, rn: u8, rt: u8) -> u32 {
        (size << 30)
            | (0b11_1000 << 24)
            | (opc << 22)
            | ((imm9.cast_unsigned() & 0x1FF) << 12)
            | ((op2 & 3) << 10)
            | ((rn as u32 & 0x1F) << 5)
            | (rt as u32 & 0x1F)
    }

    const fn enc_reg_off(
        size: u32,
        opc: u32,
        rm: u8,
        opt: u32,
        scale: bool,
        rn: u8,
        rt: u8,
    ) -> u32 {
        let s = if scale { 1 << 12 } else { 0 };
        (size << 30)
            | (0b11_1000 << 24)
            | (opc << 22)
            | (1 << 21)
            | ((rm as u32 & 0x1F) << 16)
            | ((opt & 7) << 13)
            | s
            | (0b10 << 10)
            | ((rn as u32 & 0x1F) << 5)
            | (rt as u32 & 0x1F)
    }

    const fn enc_lit(opc: u32, imm19: i32, rt: u8) -> u32 {
        (opc << 30)
            | (0b01_1000 << 24)
            | ((imm19.cast_unsigned() & 0x7_FFFF) << 5)
            | (rt as u32 & 0x1F)
    }

    const fn enc_pair(
        opc: u32,
        mode: u32,
        is_load: bool,
        imm7: i32,
        rt2: u8,
        rn: u8,
        rt: u8,
    ) -> u32 {
        let l = if is_load { 1 << 22 } else { 0 };
        (opc << 30)
            | (0b10_100 << 25)
            | ((mode & 3) << 23)
            | l
            | ((imm7.cast_unsigned() & 0x7F) << 15)
            | ((rt2 as u32 & 0x1F) << 10)
            | ((rn as u32 & 0x1F) << 5)
            | (rt as u32 & 0x1F)
    }

    #[test]
    fn single_unsigned_imm_all_widths_sign_ext_sp_zr_and_unaligned() {
        let mut core = InterpA64::with_context(CpuContext {
            pc: BASE_PC,
            sp: DATA_BASE,
            ..CpuContext::default()
        });
        let mut env = MemEnv::new();

        // Store via SP with scaled offsets and unaligned base (DATA_BASE + 1).
        core.ctx_mut().x[1] = 0x1122_3344_5566_7788;
        core.ctx_mut().x[2] = DATA_BASE.wrapping_add(1);

        // STRB W1, [SP, #3] -> writes 0x88 at DATA_BASE + 3
        assert_eq!(
            step_op(&mut core, &mut env, enc_uimm(0, 0, 3, 31, 1)),
            HaltReason::StepComplete
        );
        // STRH W1, [SP, #4] (imm12=2, scaled by 2) -> writes 0x7788 at DATA_BASE + 4
        assert_eq!(
            step_op(&mut core, &mut env, enc_uimm(1, 0, 2, 31, 1)),
            HaltReason::StepComplete
        );
        // STR W1, [SP, #8] (imm12=2, scaled by 4) -> writes 0x55667788 at DATA_BASE + 8
        assert_eq!(
            step_op(&mut core, &mut env, enc_uimm(2, 0, 2, 31, 1)),
            HaltReason::StepComplete
        );
        // STR X1, [SP, #16] (imm12=2, scaled by 8) -> writes 0x1122334455667788 at DATA_BASE + 16
        assert_eq!(
            step_op(&mut core, &mut env, enc_uimm(3, 0, 2, 31, 1)),
            HaltReason::StepComplete
        );
        // STR XZR, [SP, #24] (imm12=3) -> writes 0
        env.put_bytes(DATA_BASE.wrapping_add(24), &[0xFF; 8]);
        assert_eq!(
            step_op(&mut core, &mut env, enc_uimm(3, 0, 3, 31, 31)),
            HaltReason::StepComplete
        );
        assert_eq!(
            env.read_u64(GuestVAddr::new(DATA_BASE.wrapping_add(24))),
            Ok(0)
        );

        // Load back unsigned (pre-seed destination with all-1s to prove zero extension).
        core.ctx_mut().x[3] = u64::MAX;
        assert_eq!(
            step_op(&mut core, &mut env, enc_uimm(0, 1, 3, 31, 3)),
            HaltReason::StepComplete
        );
        assert_eq!(core.ctx().x[3], 0x88);

        core.ctx_mut().x[3] = u64::MAX;
        assert_eq!(
            step_op(&mut core, &mut env, enc_uimm(1, 1, 2, 31, 3)),
            HaltReason::StepComplete
        );
        assert_eq!(core.ctx().x[3], 0x7788);

        core.ctx_mut().x[3] = u64::MAX;
        assert_eq!(
            step_op(&mut core, &mut env, enc_uimm(2, 1, 2, 31, 3)),
            HaltReason::StepComplete
        );
        assert_eq!(core.ctx().x[3], 0x5566_7788);

        assert_eq!(
            step_op(&mut core, &mut env, enc_uimm(3, 1, 2, 31, 3)),
            HaltReason::StepComplete
        );
        assert_eq!(core.ctx().x[3], 0x1122_3344_5566_7788);
    }

    #[test]
    fn single_unsigned_imm_signed_loads_unaligned_and_prfm() {
        let mut core = InterpA64::with_context(CpuContext {
            pc: BASE_PC,
            sp: DATA_BASE,
            ..CpuContext::default()
        });
        let mut env = MemEnv::new();
        core.ctx_mut().x[1] = 0x1122_3344_5566_7788;
        core.ctx_mut().x[2] = DATA_BASE.wrapping_add(1);

        // Signed loads: negative values at DATA_BASE + 32 (0x80, 0x8001, 0x8000_0002).
        env.put_bytes(DATA_BASE.wrapping_add(32), &[0x80]);
        env.put_bytes(DATA_BASE.wrapping_add(34), &0x8001u16.to_le_bytes());
        env.put_bytes(DATA_BASE.wrapping_add(36), &0x8000_0002u32.to_le_bytes());

        // LDRSB X4 (64-bit) & LDRSB W5 (32-bit)
        assert_eq!(
            step_op(&mut core, &mut env, enc_uimm(0, 2, 32, 31, 4)),
            HaltReason::StepComplete
        );
        assert_eq!(core.ctx().x[4], 0xFFFF_FFFF_FFFF_FF80);
        assert_eq!(
            step_op(&mut core, &mut env, enc_uimm(0, 3, 32, 31, 5)),
            HaltReason::StepComplete
        );
        assert_eq!(core.ctx().x[5], 0x0000_0000_FFFF_FF80);

        // LDRSH X4 (64-bit) & LDRSH W5 (32-bit)
        assert_eq!(
            step_op(&mut core, &mut env, enc_uimm(1, 2, 17, 31, 4)),
            HaltReason::StepComplete
        );
        assert_eq!(core.ctx().x[4], 0xFFFF_FFFF_FFFF_8001);
        assert_eq!(
            step_op(&mut core, &mut env, enc_uimm(1, 3, 17, 31, 5)),
            HaltReason::StepComplete
        );
        assert_eq!(core.ctx().x[5], 0x0000_0000_FFFF_8001);

        // LDRSW X4 (64-bit)
        assert_eq!(
            step_op(&mut core, &mut env, enc_uimm(2, 2, 9, 31, 4)),
            HaltReason::StepComplete
        );
        assert_eq!(core.ctx().x[4], 0xFFFF_FFFF_8000_0002);

        // Unaligned ordinary 64-bit store & load at DATA_BASE + 1 + 64
        assert_eq!(
            step_op(&mut core, &mut env, enc_uimm(3, 0, 8, 2, 1)),
            HaltReason::StepComplete
        );
        assert_eq!(
            step_op(&mut core, &mut env, enc_uimm(3, 1, 8, 2, 6)),
            HaltReason::StepComplete
        );
        assert_eq!(core.ctx().x[6], 0x1122_3344_5566_7788);

        // PRFM unsigned imm -> NOP (no memory reads or writes)
        let reads_before = env.mem_reads;
        let writes_before = env.mem_writes;
        assert_eq!(
            step_op(&mut core, &mut env, enc_uimm(3, 2, 5, 31, 0)),
            HaltReason::StepComplete
        );
        assert_eq!(env.mem_reads, reads_before);
        assert_eq!(env.mem_writes, writes_before);
    }

    #[test]
    fn unscaled_pre_post_index_and_precise_faults() {
        let mut core = InterpA64::with_context(CpuContext {
            pc: BASE_PC,
            sp: DATA_BASE.wrapping_add(64),
            ..CpuContext::default()
        });
        let mut env = MemEnv::new();
        core.ctx_mut().x[0] = DATA_BASE.wrapping_add(64);
        core.ctx_mut().x[1] = 0xDEAD_BEEF_CAFE_BABE;

        // STUR X1, [X0, #-8] -> writes at DATA_BASE + 56, X0 unchanged
        assert_eq!(
            step_op(&mut core, &mut env, enc_simm(3, 0, -8, 0, 0, 1)),
            HaltReason::StepComplete
        );
        assert_eq!(core.ctx().x[0], DATA_BASE.wrapping_add(64));
        assert_eq!(
            env.read_u64(GuestVAddr::new(DATA_BASE.wrapping_add(56))),
            Ok(0xDEAD_BEEF_CAFE_BABE)
        );

        // LDUR X2, [X0, #-8]
        assert_eq!(
            step_op(&mut core, &mut env, enc_simm(3, 1, -8, 0, 0, 2)),
            HaltReason::StepComplete
        );
        assert_eq!(core.ctx().x[2], 0xDEAD_BEEF_CAFE_BABE);

        // PRFUM -> NOP
        let r0 = env.mem_reads;
        assert_eq!(
            step_op(&mut core, &mut env, enc_simm(3, 2, -8, 0, 0, 0)),
            HaltReason::StepComplete
        );
        assert_eq!(env.mem_reads, r0);

        // Pre-index: STR X1, [SP, #-16]! -> writes at DATA_BASE + 48, SP becomes DATA_BASE + 48
        assert_eq!(
            step_op(&mut core, &mut env, enc_simm(3, 0, -16, 3, 31, 1)),
            HaltReason::StepComplete
        );
        assert_eq!(core.ctx().sp, DATA_BASE.wrapping_add(48));
        assert_eq!(
            env.read_u64(GuestVAddr::new(DATA_BASE.wrapping_add(48))),
            Ok(0xDEAD_BEEF_CAFE_BABE)
        );

        // Post-index: LDR X3, [SP], #16 -> reads at DATA_BASE + 48, SP becomes DATA_BASE + 64
        assert_eq!(
            step_op(&mut core, &mut env, enc_simm(3, 1, 16, 1, 31, 3)),
            HaltReason::StepComplete
        );
        assert_eq!(core.ctx().x[3], 0xDEAD_BEEF_CAFE_BABE);
        assert_eq!(core.ctx().sp, DATA_BASE.wrapping_add(64));

        // Precise fault on pre-index LDR: neither X4 nor SP mutated, PC unchanged, 0 ticks.
        let pc_before = core.ctx().pc;
        let ticks_before = env.ticks;
        core.ctx_mut().x[4] = 0x1234;
        env.fault_addr = Some(DATA_BASE.wrapping_add(56));
        assert!(matches!(
            step_op(&mut core, &mut env, enc_simm(3, 1, -8, 3, 31, 4)),
            HaltReason::MemoryFault {
                fault: CpuMemoryFault {
                    access: MemoryAccessKind::Read,
                    kind: MemoryFaultKind::Unmapped,
                    ..
                },
                ..
            }
        ));
        assert_eq!(core.ctx().x[4], 0x1234);
        assert_eq!(core.ctx().sp, DATA_BASE.wrapping_add(64));
        assert_eq!(core.ctx().pc, pc_before);
        assert_eq!(env.ticks, ticks_before);

        // Precise fault on post-index STR: SP not mutated.
        env.fault_addr = Some(DATA_BASE.wrapping_add(64));
        assert!(matches!(
            step_op(&mut core, &mut env, enc_simm(3, 0, 16, 1, 31, 1)),
            HaltReason::MemoryFault {
                fault: CpuMemoryFault {
                    access: MemoryAccessKind::Write,
                    kind: MemoryFaultKind::PermissionDenied,
                    ..
                },
                ..
            }
        ));
        assert_eq!(core.ctx().sp, DATA_BASE.wrapping_add(64));
    }

    #[test]
    fn register_offset_all_extends_scaling_and_prfm() {
        let mut core = InterpA64::with_context(CpuContext {
            pc: BASE_PC,
            ..CpuContext::default()
        });
        let mut env = MemEnv::new();
        core.ctx_mut().x[0] = DATA_BASE.wrapping_add(0x100);
        // X1 has upper 32 bits non-zero and bit 31 = 1 (-4 in i32, 0xFFFF_FFFC in u32).
        core.ctx_mut().x[1] = 0xAAAA_0000_FFFF_FFFC;
        core.ctx_mut().x[2] = 0x0000_0000_0000_0003;

        // SXTW with S=1 (size=3 -> shift 3): -4 << 3 = -32 -> DATA_BASE + 0xE0
        env.put_bytes(
            DATA_BASE.wrapping_add(0xE0),
            &0x1111_2222_3333_4444u64.to_le_bytes(),
        );
        assert_eq!(
            step_op(&mut core, &mut env, enc_reg_off(3, 1, 1, 0b110, true, 0, 3)),
            HaltReason::StepComplete
        );
        assert_eq!(core.ctx().x[3], 0x1111_2222_3333_4444);

        // SXTW with S=0 (shift 0): -4 -> DATA_BASE + 0xFC
        env.put_bytes(
            DATA_BASE.wrapping_add(0xFC),
            &0x5555_6666_7777_8888u64.to_le_bytes(),
        );
        assert_eq!(
            step_op(
                &mut core,
                &mut env,
                enc_reg_off(3, 1, 1, 0b110, false, 0, 3)
            ),
            HaltReason::StepComplete
        );
        assert_eq!(core.ctx().x[3], 0x5555_6666_7777_8888);

        // UXTW with S=1 (size=2 -> shift 2): low32(0x1_0000_0004) << 2 = 16 -> DATA_BASE + 0x110
        core.ctx_mut().x[4] = 0xFFFF_0000_0000_0004;
        env.put_bytes(DATA_BASE.wrapping_add(0x110), &0xABCD_1234u32.to_le_bytes());
        assert_eq!(
            step_op(&mut core, &mut env, enc_reg_off(2, 1, 4, 0b010, true, 0, 5)),
            HaltReason::StepComplete
        );
        assert_eq!(core.ctx().x[5], 0xABCD_1234);

        // LSL (0b011) with S=1 (size=1 -> shift 1): 3 << 1 = 6 -> DATA_BASE + 0x106
        env.put_bytes(DATA_BASE.wrapping_add(0x106), &0xBEEFu16.to_le_bytes());
        assert_eq!(
            step_op(&mut core, &mut env, enc_reg_off(1, 1, 2, 0b011, true, 0, 6)),
            HaltReason::StepComplete
        );
        assert_eq!(core.ctx().x[6], 0xBEEF);

        // SXTX (0b111) with S=0 and Rm=XZR (31) -> offset 0 -> DATA_BASE + 0x100
        env.put_bytes(DATA_BASE.wrapping_add(0x100), &[0x7A]);
        assert_eq!(
            step_op(
                &mut core,
                &mut env,
                enc_reg_off(0, 1, 31, 0b111, false, 0, 7)
            ),
            HaltReason::StepComplete
        );
        assert_eq!(core.ctx().x[7], 0x7A);

        // PRFM register offset -> NOP
        let r0 = env.mem_reads;
        assert_eq!(
            step_op(&mut core, &mut env, enc_reg_off(3, 2, 2, 0b011, true, 0, 0)),
            HaltReason::StepComplete
        );
        assert_eq!(env.mem_reads, r0);
    }

    #[test]
    fn pc_relative_literal_and_prfm() {
        let mut core = InterpA64::with_context(CpuContext {
            pc: BASE_PC,
            ..CpuContext::default()
        });
        let mut env = MemEnv::new();

        // Data at PC + 16 and PC - 8
        env.put_bytes(
            BASE_PC.get().wrapping_add(16),
            &0x8000_0005u32.to_le_bytes(),
        );
        env.put_bytes(
            BASE_PC.get().wrapping_sub(8),
            &0x0102_0304_0506_0708u64.to_le_bytes(),
        );

        // LDR W0, [PC + 16] (imm19 = 4)
        core.ctx_mut().x[0] = u64::MAX;
        assert_eq!(
            step_op(&mut core, &mut env, enc_lit(0, 4, 0)),
            HaltReason::StepComplete
        );
        assert_eq!(core.ctx().x[0], 0x8000_0005);

        // LDRSW X1, [PC + 12] (PC is now BASE_PC + 4, so +12 reaches BASE_PC + 16)
        assert_eq!(
            step_op(&mut core, &mut env, enc_lit(2, 3, 1)),
            HaltReason::StepComplete
        );
        assert_eq!(core.ctx().x[1], 0xFFFF_FFFF_8000_0005);

        // LDR X2, [PC - 16] (PC is BASE_PC + 8, -16 reaches BASE_PC - 8)
        assert_eq!(
            step_op(&mut core, &mut env, enc_lit(1, -4, 2)),
            HaltReason::StepComplete
        );
        assert_eq!(core.ctx().x[2], 0x0102_0304_0506_0708);

        // PRFM literal -> NOP
        let r0 = env.mem_reads;
        assert_eq!(
            step_op(&mut core, &mut env, enc_lit(3, 4, 0)),
            HaltReason::StepComplete
        );
        assert_eq!(env.mem_reads, r0);
    }

    #[test]
    fn pair_ldp_stp_ldpsw_ldnp_stnp_and_precise_second_word_fault() {
        let mut core = InterpA64::with_context(CpuContext {
            pc: BASE_PC,
            sp: DATA_BASE.wrapping_add(64),
            ..CpuContext::default()
        });
        let mut env = MemEnv::new();

        // 64-bit STP pre-index: STP X1, X2, [SP, #-16]! (imm7 = -2, scale 8)
        core.ctx_mut().x[1] = 0x1111_2222_3333_4444;
        core.ctx_mut().x[2] = 0x5555_6666_7777_8888;
        assert_eq!(
            step_op(&mut core, &mut env, enc_pair(2, 3, false, -2, 2, 31, 1)),
            HaltReason::StepComplete
        );
        assert_eq!(core.ctx().sp, DATA_BASE.wrapping_add(48));

        // 64-bit LDP post-index: LDP X3, X4, [SP], #16
        assert_eq!(
            step_op(&mut core, &mut env, enc_pair(2, 1, true, 2, 4, 31, 3)),
            HaltReason::StepComplete
        );
        assert_eq!(core.ctx().x[3], 0x1111_2222_3333_4444);
        assert_eq!(core.ctx().x[4], 0x5555_6666_7777_8888);
        assert_eq!(core.ctx().sp, DATA_BASE.wrapping_add(64));

        // 32-bit STNP & LDNP (mode = 0) with signed offset (imm7 = -4, scale 4 -> -16)
        core.ctx_mut().x[5] = 0xFFFF_0000_8000_0001;
        core.ctx_mut().x[6] = 0xFFFF_0000_7FFF_FFFF;
        assert_eq!(
            step_op(&mut core, &mut env, enc_pair(0, 0, false, -4, 6, 31, 5)),
            HaltReason::StepComplete
        );
        core.ctx_mut().x[7] = u64::MAX;
        core.ctx_mut().x[8] = u64::MAX;
        assert_eq!(
            step_op(&mut core, &mut env, enc_pair(0, 0, true, -4, 8, 31, 7)),
            HaltReason::StepComplete
        );
        assert_eq!(core.ctx().x[7], 0x8000_0001);
        assert_eq!(core.ctx().x[8], 0x7FFF_FFFF);

        // LDPSW signed offset (mode = 2, opc = 1, imm7 = -4, scale 4 -> -16)
        assert_eq!(
            step_op(&mut core, &mut env, enc_pair(1, 2, true, -4, 10, 31, 9)),
            HaltReason::StepComplete
        );
        assert_eq!(core.ctx().x[9], 0xFFFF_FFFF_8000_0001);
        assert_eq!(core.ctx().x[10], 0x0000_0000_7FFF_FFFF);

        // Precise fault when 2nd word of LDP faults: neither Rt, Rt2 nor SP is mutated!
        core.ctx_mut().x[11] = 0xAAAA;
        core.ctx_mut().x[12] = 0xBBBB;
        env.fault_addr = Some(DATA_BASE.wrapping_add(56)); // 2nd 64-bit word at SP-16+8
        assert!(matches!(
            step_op(&mut core, &mut env, enc_pair(2, 3, true, -2, 12, 31, 11)),
            HaltReason::MemoryFault { .. }
        ));
        assert_eq!(core.ctx().x[11], 0xAAAA);
        assert_eq!(core.ctx().x[12], 0xBBBB);
        assert_eq!(core.ctx().sp, DATA_BASE.wrapping_add(64));
    }

    #[test]
    fn decode_undefined_vs_unsupported_ldst_groups() {
        // Exclusive & SIMD structures (1.1.1d) vs Unallocated
        assert!(matches!(
            decode_a64(0xC85F_7C20),
            DecodeOutcome::Decoded(DecodedInst::Atomic(_))
        )); // LDXR X0, [X1]
        assert_eq!(decode_a64(0x0900_0000), DecodeOutcome::Undefined); // bits[29:24] = 0b00_1001
        assert_eq!(decode_a64(0xC95F_7C20), DecodeOutcome::Undefined); // LDXR with bit 24 = 1
        assert!(matches!(
            decode_a64(0x0C40_7021),
            DecodeOutcome::Decoded(DecodedInst::LdSt(_))
        )); // LD1 {V1.8B}, [X1]
        assert_eq!(decode_a64(0x0C40_8021), DecodeOutcome::Unsupported); // LD2 {V1.8B, V2.8B}, [X1]
        assert_eq!(decode_a64(0x0C40_1021), DecodeOutcome::Undefined); // invalid SIMD struct opcode
        assert_eq!(decode_a64(0x8C40_7021), DecodeOutcome::Undefined); // SIMD struct bit31=1

        // Literal: bit24=1 -> Undefined; SIMD valid -> Decoded; SIMD opc=3 -> Undefined
        assert_eq!(decode_a64(0x1900_0000), DecodeOutcome::Undefined);
        assert!(matches!(
            decode_a64(0x1C00_0000),
            DecodeOutcome::Decoded(DecodedInst::LdSt(_))
        )); // LDR S0, lit
        assert_eq!(decode_a64(0xDC00_0000), DecodeOutcome::Undefined); // SIMD lit opc=3

        // Pair: SIMD valid/invalid; integer invalid opc=1/L=0 (STGP), opc=1/mode=0, opc=3
        assert!(matches!(
            decode_a64(0x2D40_0020),
            DecodeOutcome::Decoded(DecodedInst::LdSt(_))
        )); // LDP S0, S0, [X1]
        assert_eq!(decode_a64(0xED40_0020), DecodeOutcome::Undefined); // SIMD pair opc=3
        assert_eq!(
            decode_a64(enc_pair(1, 2, false, 0, 1, 2, 0)),
            DecodeOutcome::Undefined
        );
        assert_eq!(
            decode_a64(enc_pair(1, 0, true, 0, 1, 2, 0)),
            DecodeOutcome::Undefined
        );
        assert_eq!(
            decode_a64(enc_pair(3, 2, true, 0, 1, 2, 0)),
            DecodeOutcome::Undefined
        );

        // Single integer invalid opc / PRFM pre-post / unprivileged / reg-offset bad option / LSE / PAuth
        assert_eq!(
            decode_a64(enc_uimm(2, 3, 0, 1, 0)),
            DecodeOutcome::Undefined
        );
        assert_eq!(
            decode_a64(enc_uimm(3, 3, 0, 1, 0)),
            DecodeOutcome::Undefined
        );
        assert_eq!(
            decode_a64(enc_simm(3, 2, 0, 1, 1, 0)),
            DecodeOutcome::Undefined
        ); // PRFM post-index
        assert_eq!(
            decode_a64(enc_simm(3, 2, 0, 3, 1, 0)),
            DecodeOutcome::Undefined
        ); // PRFM pre-index
        assert_eq!(
            decode_a64(enc_simm(3, 1, 0, 2, 1, 0)),
            DecodeOutcome::Unsupported
        ); // LDTR
        assert_eq!(
            decode_a64(enc_simm(3, 2, 0, 2, 1, 0)),
            DecodeOutcome::Undefined
        ); // bad LDTR
        assert_eq!(
            decode_a64(enc_reg_off(3, 1, 2, 0b000, false, 1, 0)),
            DecodeOutcome::Undefined
        );
        assert_eq!(
            decode_a64(enc_reg_off(3, 1, 2, 0b100, false, 1, 0)),
            DecodeOutcome::Undefined
        );
        assert!(matches!(
            decode_a64(0xF822_0020),
            DecodeOutcome::Decoded(DecodedInst::Atomic(_))
        )); // LDADD X2, X0, [X1]
        assert_eq!(decode_a64(0xF820_0420), DecodeOutcome::Unsupported); // LDRAA X0, [X1]
        assert_eq!(decode_a64(0xF8A0_0420), DecodeOutcome::Unsupported); // LDRAB X0, [X1]
        assert_eq!(decode_a64(0xF8E0_0C20), DecodeOutcome::Unsupported); // LDRAB X0, [X1, #-8]!
        assert_eq!(decode_a64(0xB820_0420), DecodeOutcome::Undefined); // invalid op2=1 size!=3

        // Single SIMD: valid -> Decoded, invalid -> Undefined
        assert!(matches!(
            decode_a64(0xFD40_0020),
            DecodeOutcome::Decoded(DecodedInst::LdSt(_))
        )); // LDR D0, [X1]
        assert!(matches!(
            decode_a64(0x3DC0_0020),
            DecodeOutcome::Decoded(DecodedInst::LdSt(_))
        )); // LDR Q0, [X1]
        assert_eq!(decode_a64(0x7DC0_0020), DecodeOutcome::Undefined); // SIMD size=1 opc=3
        assert_eq!(decode_a64(0xFC40_0820), DecodeOutcome::Undefined); // SIMD op2=2 (no LDTR)
        assert!(matches!(
            decode_a64(0xFC40_0420),
            DecodeOutcome::Decoded(DecodedInst::LdSt(_))
        )); // SIMD post-index
        assert!(matches!(
            decode_a64(0xFC62_6820),
            DecodeOutcome::Decoded(DecodedInst::LdSt(_))
        )); // SIMD reg offset
        assert_eq!(decode_a64(0xFC62_0820), DecodeOutcome::Undefined); // SIMD reg offset bad opt
        assert_eq!(decode_a64(0xFC62_0020), DecodeOutcome::Undefined); // SIMD bit21=1 op2=0
    }

    const fn enc_simd_uimm(size: u32, opc: u32, imm12: u32, rn: u32, rt: u32) -> u32 {
        0x3D00_0000 | (size << 30) | (opc << 22) | ((imm12 & 0xFFF) << 10) | (rn << 5) | rt
    }

    const fn enc_simd_simm(size: u32, opc: u32, imm9: i32, op2: u32, rn: u32, rt: u32) -> u32 {
        0x3C00_0000
            | (size << 30)
            | (opc << 22)
            | ((imm9.cast_unsigned() & 0x1FF) << 12)
            | (op2 << 10)
            | (rn << 5)
            | rt
    }

    const fn enc_simd_reg(
        size: u32,
        opc: u32,
        rm: u32,
        opt: u32,
        s: bool,
        rn: u32,
        rt: u32,
    ) -> u32 {
        let s_bit = if s { 1 << 12 } else { 0 };
        0x3C20_0800 | (size << 30) | (opc << 22) | (rm << 16) | (opt << 13) | s_bit | (rn << 5) | rt
    }

    const fn enc_simd_lit(opc: u32, imm19: i32, rt: u32) -> u32 {
        0x1C00_0000 | (opc << 30) | ((imm19.cast_unsigned() & 0x7_FFFF) << 5) | rt
    }

    const fn enc_simd_pair(
        opc: u32,
        mode: u32,
        is_load: bool,
        imm7: i32,
        rt2: u32,
        rn: u32,
        rt: u32,
    ) -> u32 {
        let l_bit = if is_load { 1 << 22 } else { 0 };
        0x2C00_0000
            | (opc << 30)
            | (mode << 23)
            | l_bit
            | ((imm7.cast_unsigned() & 0x7F) << 15)
            | (rt2 << 10)
            | (rn << 5)
            | rt
    }

    #[test]
    fn simd_single_load_store() {
        let mut core = InterpA64::with_context(CpuContext {
            pc: BASE_PC,
            sp: DATA_BASE.wrapping_add(128),
            ..CpuContext::default()
        });
        let mut env = MemEnv::new();
        core.ctx_mut().x[1] = DATA_BASE;
        core.ctx_mut().v[0] = 0x0102_0304_0506_0708_1122_3344_5566_7788;

        // Single unsigned imm store & load for B/H/S/D/Q, verifying upper-bit zeroing on B/H/S/D.
        for (size, opc_st, opc_ld, imm12, expected) in [
            (0u32, 0u32, 1u32, 3u32, 0x88u128),
            (1, 0, 1, 2, 0x7788u128),
            (2, 0, 1, 2, 0x5566_7788u128),
            (3, 0, 1, 2, 0x1122_3344_5566_7788u128),
            (0, 2, 3, 2, 0x0102_0304_0506_0708_1122_3344_5566_7788u128),
        ] {
            assert_eq!(
                step_op(
                    &mut core,
                    &mut env,
                    enc_simd_uimm(size, opc_st, imm12, 1, 0)
                ),
                HaltReason::StepComplete
            );
            core.ctx_mut().v[2] = u128::MAX;
            assert_eq!(
                step_op(
                    &mut core,
                    &mut env,
                    enc_simd_uimm(size, opc_ld, imm12, 1, 2)
                ),
                HaltReason::StepComplete
            );
            assert_eq!(core.ctx().v[2], expected);
        }

        // Unscaled, PreIndex, PostIndex (D width)
        core.ctx_mut().x[3] = DATA_BASE.wrapping_add(64);
        assert_eq!(
            step_op(&mut core, &mut env, enc_simd_simm(3, 0, -8, 3, 3, 0)), // STR D0, [X3, #-8]!
            HaltReason::StepComplete
        );
        assert_eq!(core.ctx().x[3], DATA_BASE.wrapping_add(56));
        core.ctx_mut().v[4] = u128::MAX;
        assert_eq!(
            step_op(&mut core, &mut env, enc_simd_simm(3, 1, 8, 1, 3, 4)), // LDR D4, [X3], #8
            HaltReason::StepComplete
        );
        assert_eq!(core.ctx().v[4], 0x1122_3344_5566_7788);
        assert_eq!(core.ctx().x[3], DATA_BASE.wrapping_add(64));
        core.ctx_mut().v[5] = u128::MAX;
        assert_eq!(
            step_op(&mut core, &mut env, enc_simd_simm(3, 1, -8, 0, 3, 5)), // LDUR D5, [X3, #-8]
            HaltReason::StepComplete
        );
        assert_eq!(core.ctx().v[5], 0x1122_3344_5566_7788);

        // Register offset (Q width, scaled vs unscaled, Uxtw/Sxtw/X64)
        core.ctx_mut().x[6] = 0xFFFF_FFFF_0000_0002; // Uxtw -> 2, scaled by 16 -> +32
        core.ctx_mut().v[7] = 0;
        assert_eq!(
            step_op(
                &mut core,
                &mut env,
                enc_simd_reg(0, 3, 6, 0b010, true, 1, 7)
            ),
            HaltReason::StepComplete
        );
        assert_eq!(core.ctx().v[7], 0x0102_0304_0506_0708_1122_3344_5566_7788);
        core.ctx_mut().x[6] = 32;
        core.ctx_mut().v[8] = 0;
        assert_eq!(
            step_op(
                &mut core,
                &mut env,
                enc_simd_reg(0, 3, 6, 0b011, false, 1, 8)
            ),
            HaltReason::StepComplete
        );
        assert_eq!(core.ctx().v[8], 0x0102_0304_0506_0708_1122_3344_5566_7788);
        core.ctx_mut().x[6] = u64::from((-1i32).cast_unsigned()); // Sxtw -> -1, scaled by 8 -> -8
        core.ctx_mut().v[9] = u128::MAX;
        assert_eq!(
            step_op(
                &mut core,
                &mut env,
                enc_simd_reg(3, 1, 6, 0b110, true, 3, 9)
            ),
            HaltReason::StepComplete
        );
        assert_eq!(core.ctx().v[9], 0x1122_3344_5566_7788);
    }

    #[test]
    fn simd_literal_and_pair_load_store() {
        let mut core = InterpA64::with_context(CpuContext {
            pc: BASE_PC,
            sp: DATA_BASE.wrapping_add(128),
            ..CpuContext::default()
        });
        let mut env = MemEnv::new();

        // Literal S/D/Q
        let lit_pc = core.ctx().pc.get();
        let lit_val: u128 = 0xAABB_CCDD_EEFF_0011_2233_4455_6677_8899;
        env.put_bytes(lit_pc.wrapping_add(64), &lit_val.to_le_bytes());
        core.ctx_mut().v[10] = u128::MAX;
        assert_eq!(
            step_op(&mut core, &mut env, enc_simd_lit(0, 16, 10)), // LDR S10, [PC+64]
            HaltReason::StepComplete
        );
        assert_eq!(core.ctx().v[10], 0x6677_8899);
        core.ctx_mut().v[11] = u128::MAX;
        assert_eq!(
            step_op(&mut core, &mut env, enc_simd_lit(1, 15, 11)), // LDR D11, [PC+60]
            HaltReason::StepComplete
        );
        assert_eq!(core.ctx().v[11], 0x2233_4455_6677_8899);
        core.ctx_mut().v[12] = 0;
        assert_eq!(
            step_op(&mut core, &mut env, enc_simd_lit(2, 14, 12)), // LDR Q12, [PC+56]
            HaltReason::StepComplete
        );
        assert_eq!(core.ctx().v[12], lit_val);
    }

    #[test]
    fn simd_pair_load_store_and_precise_fault() {
        let mut core = InterpA64::with_context(CpuContext {
            pc: BASE_PC,
            sp: DATA_BASE.wrapping_add(128),
            ..CpuContext::default()
        });
        let mut env = MemEnv::new();

        // Pair LDP/STP/LDNP/STNP for S, D, Q + precise 2nd-word fault
        core.ctx_mut().v[13] = 0x1111_2222_3333_4444_5555_6666_7777_8888;
        core.ctx_mut().v[14] = 0x9999_AAAA_BBBB_CCCC_DDDD_EEEE_FFFF_0000;
        // STP Q13, Q14, [SP, #-32]!
        assert_eq!(
            step_op(
                &mut core,
                &mut env,
                enc_simd_pair(2, 3, false, -2, 14, 31, 13)
            ),
            HaltReason::StepComplete
        );
        assert_eq!(core.ctx().sp, DATA_BASE.wrapping_add(96));
        // LDP Q15, Q16, [SP], #32
        assert_eq!(
            step_op(
                &mut core,
                &mut env,
                enc_simd_pair(2, 1, true, 2, 16, 31, 15)
            ),
            HaltReason::StepComplete
        );
        assert_eq!(core.ctx().v[15], core.ctx().v[13]);
        assert_eq!(core.ctx().v[16], core.ctx().v[14]);
        assert_eq!(core.ctx().sp, DATA_BASE.wrapping_add(128));

        // STNP/LDNP S with offset (stride 4) & D with offset (stride 8)
        assert_eq!(
            step_op(
                &mut core,
                &mut env,
                enc_simd_pair(0, 0, false, -2, 14, 31, 13)
            ),
            HaltReason::StepComplete
        );
        core.ctx_mut().v[17] = u128::MAX;
        core.ctx_mut().v[18] = u128::MAX;
        assert_eq!(
            step_op(
                &mut core,
                &mut env,
                enc_simd_pair(0, 0, true, -2, 18, 31, 17)
            ),
            HaltReason::StepComplete
        );
        assert_eq!(core.ctx().v[17], 0x7777_8888);
        assert_eq!(core.ctx().v[18], 0xFFFF_0000);

        assert_eq!(
            step_op(
                &mut core,
                &mut env,
                enc_simd_pair(1, 2, false, -2, 14, 31, 13)
            ),
            HaltReason::StepComplete
        );
        core.ctx_mut().v[19] = u128::MAX;
        core.ctx_mut().v[20] = u128::MAX;
        assert_eq!(
            step_op(
                &mut core,
                &mut env,
                enc_simd_pair(1, 2, true, -2, 20, 31, 19)
            ),
            HaltReason::StepComplete
        );
        assert_eq!(core.ctx().v[19], 0x5555_6666_7777_8888);
        assert_eq!(core.ctx().v[20], 0xDDDD_EEEE_FFFF_0000);

        // Precise fault on 2nd register of LDP Q
        env.fault_addr = Some(DATA_BASE.wrapping_add(112));
        core.ctx_mut().v[21] = 0xAA;
        core.ctx_mut().v[22] = 0xBB;
        assert!(matches!(
            step_op(
                &mut core,
                &mut env,
                enc_simd_pair(2, 3, true, -2, 22, 31, 21)
            ),
            HaltReason::MemoryFault { .. }
        ));
        assert_eq!(core.ctx().v[21], 0xAA);
        assert_eq!(core.ctx().v[22], 0xBB);
        assert_eq!(core.ctx().sp, DATA_BASE.wrapping_add(128));
    }

    const fn enc_ldst1(
        is_q: bool,
        is_load: bool,
        post_rm: Option<u32>,
        opcode: u32,
        size: u32,
        rn: u32,
        rt: u32,
    ) -> u32 {
        let q = if is_q { 1 << 30 } else { 0 };
        let l = if is_load { 1 << 22 } else { 0 };
        let post = match post_rm {
            Some(rm) => (1 << 23) | ((rm & 0x1F) << 16),
            None => 0,
        };
        0x0C00_0000 | q | l | post | (opcode << 12) | (size << 10) | (rn << 5) | rt
    }

    #[test]
    fn simd_ld1_st1_multi_regs_and_post_index() {
        let mut core = InterpA64::with_context(CpuContext {
            pc: BASE_PC,
            ..CpuContext::default()
        });
        let mut env = MemEnv::new();
        core.ctx_mut().x[1] = DATA_BASE;

        // ST1 4x 128-bit regs (V30, V31, V0, V1 wrap modulo 32) with post-index imm (+64)
        let vals = [
            0x1111_2222_3333_4444_5555_6666_7777_8888u128,
            0x9999_AAAA_BBBB_CCCC_DDDD_EEEE_FFFF_0000u128,
            0x0102_0304_0506_0708_090A_0B0C_0D0E_0F10u128,
            0xF1F2_F3F4_F5F6_F7F8_F9FA_FBFC_FDFE_FF01u128,
        ];
        core.ctx_mut().v[30] = vals[0];
        core.ctx_mut().v[31] = vals[1];
        core.ctx_mut().v[0] = vals[2];
        core.ctx_mut().v[1] = vals[3];
        assert_eq!(
            step_op(
                &mut core,
                &mut env,
                enc_ldst1(true, false, Some(31), 0b0010, 0, 1, 30)
            ),
            HaltReason::StepComplete
        );
        assert_eq!(core.ctx().x[1], DATA_BASE.wrapping_add(64));

        // LD1 4x 128-bit regs no-offset into V4..V7
        core.ctx_mut().x[1] = DATA_BASE;
        assert_eq!(
            step_op(
                &mut core,
                &mut env,
                enc_ldst1(true, true, None, 0b0010, 2, 1, 4)
            ),
            HaltReason::StepComplete
        );
        assert_eq!(core.ctx().v[4], vals[0]);
        assert_eq!(core.ctx().v[5], vals[1]);
        assert_eq!(core.ctx().v[6], vals[2]);
        assert_eq!(core.ctx().v[7], vals[3]);
        assert_eq!(core.ctx().x[1], DATA_BASE);

        // ST1 / LD1 2x 64-bit regs (1D) with post-index register X2 = 24, verifying upper-64 zeroing
        core.ctx_mut().x[1] = DATA_BASE.wrapping_add(128);
        core.ctx_mut().x[2] = 24;
        assert_eq!(
            step_op(
                &mut core,
                &mut env,
                enc_ldst1(false, false, Some(2), 0b1010, 3, 1, 4)
            ),
            HaltReason::StepComplete
        );
        assert_eq!(core.ctx().x[1], DATA_BASE.wrapping_add(152));
        core.ctx_mut().x[1] = DATA_BASE.wrapping_add(128);
        core.ctx_mut().v[8] = u128::MAX;
        core.ctx_mut().v[9] = u128::MAX;
        assert_eq!(
            step_op(
                &mut core,
                &mut env,
                enc_ldst1(false, true, Some(31), 0b1010, 3, 1, 8)
            ),
            HaltReason::StepComplete
        );
        assert_eq!(core.ctx().v[8], vals[0] & u128::from(u64::MAX));
        assert_eq!(core.ctx().v[9], vals[1] & u128::from(u64::MAX));
        assert_eq!(core.ctx().x[1], DATA_BASE.wrapping_add(144));

        // 1-reg and 3-reg LD1 + precise fault on 2nd reg leaves V10..V12 & X1 unchanged
        core.ctx_mut().x[1] = DATA_BASE;
        assert_eq!(
            step_op(
                &mut core,
                &mut env,
                enc_ldst1(true, true, None, 0b0111, 1, 1, 10)
            ),
            HaltReason::StepComplete
        );
        assert_eq!(core.ctx().v[10], vals[0]);

        env.fault_addr = Some(DATA_BASE.wrapping_add(16));
        core.ctx_mut().v[11] = 0xAA;
        core.ctx_mut().v[12] = 0xBB;
        assert!(matches!(
            step_op(
                &mut core,
                &mut env,
                enc_ldst1(true, true, Some(31), 0b0110, 0, 1, 10)
            ),
            HaltReason::MemoryFault { .. }
        ));
        assert_eq!(core.ctx().v[10], vals[0]);
        assert_eq!(core.ctx().v[11], 0xAA);
        assert_eq!(core.ctx().v[12], 0xBB);
        assert_eq!(core.ctx().x[1], DATA_BASE);
    }

    #[test]
    fn simd_pair_s_and_d_memory_stride() {
        let mut core = InterpA64::with_context(CpuContext {
            pc: BASE_PC,
            ..CpuContext::default()
        });
        let mut env = MemEnv::new();
        core.ctx_mut().x[1] = DATA_BASE;
        core.ctx_mut().v[0] = 0x1122_3344_5566_7788u128;
        core.ctx_mut().v[1] = 0x99AA_BBCC_DDEE_FF00u128;

        // STP S0, S1, [X1] must place S1 at offset +4 (not +16)
        assert_eq!(
            step_op(&mut core, &mut env, enc_simd_pair(0, 2, false, 0, 1, 1, 0)),
            HaltReason::StepComplete
        );
        assert_eq!(
            env.read_bytes::<4>(GuestVAddr::new(DATA_BASE.wrapping_add(4))),
            Ok(0xDDEE_FF00u32.to_le_bytes())
        );

        // STP D0, D1, [X1, #32] must place D1 at offset +40 (not +48)
        assert_eq!(
            step_op(&mut core, &mut env, enc_simd_pair(1, 2, false, 4, 1, 1, 0)),
            HaltReason::StepComplete
        );
        assert_eq!(
            env.read_bytes::<8>(GuestVAddr::new(DATA_BASE.wrapping_add(40))),
            Ok(0x99AA_BBCC_DDEE_FF00u64.to_le_bytes())
        );
    }
}
