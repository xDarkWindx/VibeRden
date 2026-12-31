//! Loads and stores of structures of vector elements: `LD1`-`LD4`, `ST1`-`ST4` and `LD1R`-`LD4R`.

use viberden_types::addr::GuestVAddr;
use viberden_types::cpu::{CpuEnv, CpuMemoryFault};

use crate::core::InterpA64;
use crate::decode::{DecodeOutcome, DecodedInst, low_u8};
use crate::exec_ldst::{LdStInst, SimdWidth, read_simd_width, write_simd_width};

/// Most registers that one of these instructions names.
const MAX_REGS: usize = 4;

/// Which elements of the registers the instruction moves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Elements {
    /// All of them, 8 or 16 bytes per register.
    All {
        is_q: bool,
        /// `LD2`-`LD4`: memory holds the first element of every register, then the second of every
        /// register and so on, each of this size. `LD1` has one register after another.
        interleaved: Option<SimdWidth>,
    },
    /// One of each register. The others keep what they hold.
    One { width: SimdWidth, index: u8 },
    /// One in memory for each register, which fills its 8 or 16 bytes.
    Repeated { width: SimdWidth, is_q: bool },
}

/// A decoded load or store of structures.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SimdStruct {
    is_load: bool,
    elements: Elements,
    /// Registers from `rt` on, with `V0` after `V31`.
    regs: u8,
    rt: u8,
    rn: u8,
    /// Number of the register to add to the address afterwards, 31 for the bytes moved.
    post_index_rm: Option<u8>,
}

const fn element_width(size: u32) -> SimdWidth {
    match size & 0b11 {
        0b00 => SimdWidth::B,
        0b01 => SimdWidth::H,
        0b10 => SimdWidth::S,
        _ => SimdWidth::D,
    }
}

/// Decodes the encodings with bits 29 to 25 as `00110`.
pub(crate) fn decode(op: u32) -> DecodeOutcome {
    if (op >> 31) != 0 {
        return DecodeOutcome::Undefined;
    }
    let is_single = ((op >> 24) & 1) != 0;
    let is_post = ((op >> 23) & 1) != 0;
    let rm = low_u8((op >> 16) & 0x1F);
    // Without a step after the access the field of its register is zero.
    if !is_post && rm != 0 {
        return DecodeOutcome::Undefined;
    }
    let elements = if is_single {
        one_element(op)
    } else {
        all_elements(op)
    };
    let Some((elements, regs)) = elements else {
        return DecodeOutcome::Undefined;
    };
    DecodeOutcome::Decoded(DecodedInst::LdSt(LdStInst::SimdStruct(SimdStruct {
        is_load: ((op >> 22) & 1) != 0,
        elements,
        regs,
        rt: low_u8(op & 0x1F),
        rn: low_u8((op >> 5) & 0x1F),
        post_index_rm: is_post.then_some(rm),
    })))
}

/// The elements and the number of registers of "load/store multiple structures".
fn all_elements(op: u32) -> Option<(Elements, u8)> {
    if ((op >> 21) & 1) != 0 {
        return None;
    }
    let is_q = ((op >> 30) & 1) != 0;
    let size = (op >> 10) & 0b11;
    let (regs, is_interleaved) = match (op >> 12) & 0xF {
        0b0000 => (4, true),
        0b0010 => (4, false),
        0b0100 => (3, true),
        0b0110 => (3, false),
        0b0111 => (1, false),
        0b1000 => (2, true),
        0b1010 => (2, false),
        _ => return None,
    };
    // One element of 64 bits per register leaves nothing to interleave.
    if is_interleaved && size == 0b11 && !is_q {
        return None;
    }
    let interleaved = is_interleaved.then_some(element_width(size));
    Some((Elements::All { is_q, interleaved }, regs))
}

/// The elements and the number of registers of "load/store single structure".
fn one_element(op: u32) -> Option<(Elements, u8)> {
    let q = (op >> 30) & 1;
    let is_load = ((op >> 22) & 1) != 0;
    let r = (op >> 21) & 1;
    let opcode = (op >> 13) & 0b111;
    let s = (op >> 12) & 1;
    let size = (op >> 10) & 0b11;
    let regs = low_u8((((opcode & 1) << 1) | r).saturating_add(1));
    let index = (q << 3) | (s << 2) | size;
    let elements = match (opcode >> 1, size) {
        (0b00, _) => Elements::One {
            width: SimdWidth::B,
            index: low_u8(index),
        },
        (0b01, 0b00 | 0b10) => Elements::One {
            width: SimdWidth::H,
            index: low_u8(index >> 1),
        },
        (0b10, 0b00) => Elements::One {
            width: SimdWidth::S,
            index: low_u8(index >> 2),
        },
        (0b10, 0b01) if s == 0 => Elements::One {
            width: SimdWidth::D,
            index: low_u8(index >> 3),
        },
        (0b11, _) if is_load && s == 0 => Elements::Repeated {
            width: element_width(size),
            is_q: q != 0,
        },
        _ => return None,
    };
    Some((elements, regs))
}

const fn width_bytes(width: SimdWidth) -> u8 {
    match width {
        SimdWidth::B => 1,
        SimdWidth::H => 2,
        SimdWidth::S => 4,
        SimdWidth::D => 8,
        SimdWidth::Q => 16,
    }
}

/// `value`, of `width`, again and again in the 8 or 16 bytes of a register.
fn repeated(value: u128, width: SimdWidth, is_q: bool) -> u128 {
    let bits = if is_q { 128 } else { 64 };
    let mut filled = u32::from(width_bytes(width)).wrapping_mul(8);
    let mut out = value;
    while filled < bits {
        out |= out.wrapping_shl(filled);
        filled = filled.wrapping_mul(2);
    }
    out
}

/// A register or a piece of memory, counted from the first, and a byte in it.
type Place = (usize, usize);

/// Where every byte is in memory and in the registers when elements of `element` bytes take turns.
/// Memory is a row of pieces as large as a register.
fn places(regs: u8, reg_bytes: u8, element: u8) -> impl Iterator<Item = (Place, Place)> {
    let in_registers = (0..reg_bytes)
        .step_by(usize::from(element))
        .flat_map(move |start| (0..regs).map(move |reg| (reg, start)))
        .flat_map(move |(reg, start)| (0..element).map(move |at| (reg, start.wrapping_add(at))))
        .map(|(reg, at)| (usize::from(reg), usize::from(at)));
    let in_memory = (0..usize::from(regs))
        .flat_map(move |piece| (0..usize::from(reg_bytes)).map(move |at| (piece, at)));
    in_memory.zip(in_registers)
}

/// The bytes of `from`, each moved from the first place of a pair to the second.
fn moved(from: [u128; MAX_REGS], places: impl Iterator<Item = (Place, Place)>) -> [u128; MAX_REGS] {
    let from = from.map(u128::to_le_bytes);
    let mut to = [[0_u8; 16]; MAX_REGS];
    for ((source, source_at), (dest, dest_at)) in places {
        let byte = from.get(source).and_then(|value| value.get(source_at));
        let slot = to.get_mut(dest).and_then(|value| value.get_mut(dest_at));
        if let (Some(byte), Some(slot)) = (byte, slot) {
            *slot = *byte;
        }
    }
    to.map(u128::from_le_bytes)
}

impl SimdStruct {
    /// The size of one access. There is one for each register.
    const fn piece(self) -> SimdWidth {
        match self.elements {
            Elements::All { is_q: true, .. } => SimdWidth::Q,
            Elements::All { is_q: false, .. } => SimdWidth::D,
            Elements::One { width, .. } | Elements::Repeated { width, .. } => width,
        }
    }

    /// What the registers hold once `memory` is read, if they held `held`.
    fn loaded(self, memory: [u128; MAX_REGS], held: [u128; MAX_REGS]) -> [u128; MAX_REGS] {
        match self.elements {
            Elements::All { interleaved, .. } => match interleaved {
                Some(width) => moved(
                    memory,
                    places(self.regs, width_bytes(self.piece()), width_bytes(width)),
                ),
                None => memory,
            },
            Elements::One { width, index } => {
                let bits = u32::from(width_bytes(width)).wrapping_mul(8);
                let shift = u32::from(index).wrapping_mul(bits);
                let element = (1_u128.wrapping_shl(bits).wrapping_sub(1)).wrapping_shl(shift);
                let mut out = held;
                for (out, value) in out.iter_mut().zip(memory) {
                    *out = (*out & !element) | value.wrapping_shl(shift);
                }
                out
            }
            Elements::Repeated { width, is_q } => memory.map(|value| repeated(value, width, is_q)),
        }
    }

    /// What goes to memory from registers that hold `held`. Only the bytes of a piece count.
    fn stored(self, held: [u128; MAX_REGS]) -> [u128; MAX_REGS] {
        match self.elements {
            Elements::All {
                interleaved: Some(width),
                ..
            } => moved(
                held,
                places(self.regs, width_bytes(self.piece()), width_bytes(width))
                    .map(|(memory, register)| (register, memory)),
            ),
            // There is no store that repeats.
            Elements::All { .. } | Elements::Repeated { .. } => held,
            Elements::One { width, index } => {
                let shift = u32::from(index)
                    .wrapping_mul(u32::from(width_bytes(width)))
                    .wrapping_mul(8);
                held.map(|value| value.wrapping_shr(shift))
            }
        }
    }
}

/// Runs the instruction. A fault leaves every register as it was.
pub(crate) fn execute<E: CpuEnv>(
    core: &mut InterpA64,
    env: &mut E,
    inst: SimdStruct,
) -> Result<(), CpuMemoryFault> {
    let base = core.read_gpr_or_sp(inst.rn);
    let piece = inst.piece();
    let piece_bytes = u64::from(width_bytes(piece));
    let addresses = (0..inst.regs)
        .map(|at| GuestVAddr::new(base.wrapping_add(u64::from(at).wrapping_mul(piece_bytes))));
    let numbers = [0, 1, 2, 3].map(|at| inst.rt.wrapping_add(at) & 31);
    let held = numbers.map(|number| core.read_simd(number));

    if inst.is_load {
        let mut memory = [0; MAX_REGS];
        for (value, addr) in memory.iter_mut().zip(addresses) {
            *value = read_simd_width(env, addr, piece)?;
        }
        let registers = numbers.into_iter().zip(inst.loaded(memory, held));
        for (number, value) in registers.take(usize::from(inst.regs)) {
            core.write_simd(number, value);
        }
    } else {
        for (value, addr) in inst.stored(held).into_iter().zip(addresses) {
            write_simd_width(env, addr, piece, value)?;
        }
    }

    if let Some(rm) = inst.post_index_rm {
        let step = if rm == 31 {
            u64::from(inst.regs).wrapping_mul(piece_bytes)
        } else {
            core.read_gpr_or_zr(rm)
        };
        core.write_gpr_or_sp(inst.rn, base.wrapping_add(step));
    }
    Ok(())
}

#[cfg(test)]
#[expect(
    clippy::cast_possible_truncation,
    clippy::arithmetic_side_effects,
    reason = "small numbers on test data"
)]
mod tests {
    use viberden_types::cpu::{CpuContext, HaltReason};

    use super::*;
    use crate::decode::decode_a64;
    use crate::exec_ldst::tests::{BASE_PC, DATA_BASE, MemEnv, step_op};

    /// Bytes of memory that the tests look at, half of them before the address of the access.
    const AROUND: u64 = 128;

    fn low(value: u32) -> usize {
        usize::try_from(value).unwrap_or(usize::MAX)
    }

    /// Different in every byte of every register, and from the bytes of [`memory`].
    fn registers() -> [u128; 32] {
        std::array::from_fn(|reg| {
            let bytes: [u8; 16] = std::array::from_fn(|at| (reg * 7 + at * 13 + 0x80) as u8);
            u128::from_le_bytes(bytes)
        })
    }

    fn memory() -> Vec<u8> {
        (0..AROUND * 2).map(|at| (at * 5 + 3) as u8).collect()
    }

    /// The operation of the instruction as the manual of the architecture writes it, an element at a
    /// time. `None` for what is not allocated, else the bytes that the address moves on by when no
    /// register says so.
    fn by_the_manual(op: u32, v: &mut [u128; 32], memory: &mut [u8]) -> Option<usize> {
        let field = |at: u32, bits: u32| (op >> at) & ((1 << bits) - 1);
        let (q, r, rt) = (field(30, 1), field(21, 1), low(field(0, 5)));
        let is_load = field(22, 1) == 1;
        let mut offs = low(AROUND as u32);
        let start = offs;
        let mut element = |v: &mut [u128; 32], reg: usize, index: usize, bytes: usize| {
            for byte in 0..bytes {
                let shift = (index * bytes + byte) * 8;
                if is_load {
                    v[reg] &= !(0xFF_u128 << shift);
                    v[reg] |= u128::from(memory[offs + byte]) << shift;
                } else {
                    memory[offs + byte] = (v[reg] >> shift) as u8;
                }
            }
            offs += bytes;
        };
        if field(24, 1) == 0 {
            if r == 1 {
                return None;
            }
            let size = field(10, 2);
            let (rpt, selem) = match field(12, 4) {
                0b0000 => (1, 4),
                0b0010 => (4, 1),
                0b0100 => (1, 3),
                0b0110 => (3, 1),
                0b0111 => (1, 1),
                0b1000 => (1, 2),
                0b1010 => (2, 1),
                _ => return None,
            };
            if size == 3 && q == 0 && selem != 1 {
                return None;
            }
            let ebytes = 1_usize << size;
            for r in 0..rpt {
                for e in 0..(8 << q) / ebytes {
                    for s in 0..selem {
                        let reg = (rt + r + s) % 32;
                        if is_load && e == 0 {
                            v[reg] = 0;
                        }
                        element(v, reg, e, ebytes);
                    }
                }
            }
        } else {
            let (s, size) = (field(12, 1), field(10, 2));
            let selem = low((field(13, 1) << 1) + r + 1);
            let mut scale = field(14, 2);
            let mut index = 0;
            let mut replicate = false;
            match scale {
                3 => {
                    if !is_load || s == 1 {
                        return None;
                    }
                    scale = size;
                    replicate = true;
                }
                0 => index = (q << 3) | (s << 2) | size,
                1 => {
                    if size & 1 != 0 {
                        return None;
                    }
                    index = (q << 2) | (s << 1) | (size >> 1);
                }
                _ => {
                    if size & 2 != 0 {
                        return None;
                    }
                    if size & 1 == 0 {
                        index = (q << 1) | s;
                    } else {
                        if s == 1 {
                            return None;
                        }
                        index = q;
                        scale = 3;
                    }
                }
            }
            let ebytes = 1_usize << scale;
            for s in 0..selem {
                let reg = (rt + s) % 32;
                element(v, reg, low(index), ebytes);
                if replicate {
                    let value = v[reg] & (u128::MAX >> (128 - ebytes * 8));
                    v[reg] = 0;
                    for e in 0..(8 << q) / ebytes {
                        v[reg] |= value << (e * ebytes * 8);
                    }
                }
            }
        }
        Some(offs - start)
    }

    #[test]
    fn every_encoding_does_what_the_manual_says() {
        const STEP: u64 = 0x123;
        let mut run = 0;
        for bits in 0..0x2000_u32 {
            let post = match bits & 0b11 {
                0 => 0,
                1 => (1 << 23) | (31 << 16),
                2 => (1 << 23) | (2 << 16),
                // No step, but a register for it.
                _ => 2 << 16,
            };
            // `V30` has the instruction go on at `V0`.
            let rt = if bits & 0b100 == 0 { 3 } else { 30 };
            let op = 0x0C00_0020
                | post
                | rt
                | ((bits >> 3) & 1) << 30
                | ((bits >> 4) & 1) << 24
                | ((bits >> 5) & 1) << 22
                | ((bits >> 6) & 1) << 21
                | (bits >> 7) << 10;
            let mut core = InterpA64::with_context(CpuContext {
                pc: BASE_PC,
                v: registers(),
                ..CpuContext::default()
            });
            core.ctx_mut().x[1] = DATA_BASE + AROUND;
            core.ctx_mut().x[2] = STEP;
            let mut env = MemEnv::new();
            env.put_bytes(DATA_BASE, &memory());
            let halt = step_op(&mut core, &mut env, op);

            let (mut v, mut bytes) = (registers(), memory());
            let moved = by_the_manual(op, &mut v, &mut bytes).filter(|_| bits & 0b11 != 3);
            let Some(moved) = moved else {
                assert_eq!(
                    halt,
                    HaltReason::UndefinedInstruction {
                        pc: BASE_PC,
                        opcode: op
                    }
                );
                continue;
            };
            assert_eq!(halt, HaltReason::StepComplete, "{op:#010x}");
            assert_eq!(core.ctx().v, v, "{op:#010x}");
            assert_eq!(env.bytes(DATA_BASE, bytes.len()), bytes, "{op:#010x}");
            let step = match bits & 0b11 {
                0 => 0,
                1 => moved as u64,
                _ => STEP,
            };
            assert_eq!(core.ctx().x[1], DATA_BASE + AROUND + step, "{op:#010x}");
            run += 1;
        }
        // 7 shapes of whole registers with 4 sizes in 2 widths, but 3 of them without 1D; 4 numbers
        // of registers with 16, 8, 4 and 2 places for one element, and as loads with 8 ways to repeat
        // one. All with 3 steps and from 2 registers on.
        let whole = 7 * 4 * 2 - 3;
        let one = 4 * (16 + 8 + 4 + 2);
        assert_eq!(run, (2 * whole + 2 * one + 4 * 8) * 3 * 2);
        assert_eq!(decode_a64(0x8C40_0021), DecodeOutcome::Undefined, "bit 31");
        assert_eq!(decode_a64(0x8D40_0021), DecodeOutcome::Undefined, "bit 31");
    }

    #[test]
    fn a_fault_leaves_the_registers_as_they_were() {
        for (op, bytes) in [
            (0x4CDF_0BFE, 64), // ld4 {v30.4s, v31.4s, v0.4s, v1.4s}, [sp], #64
            (0x4DFF_EBFE, 16), // ld4r {v30.4s, v31.4s, v0.4s, v1.4s}, [sp], #16
            (0x0DFF_33FE, 4),  // ld4 {v30.b, v31.b, v0.b, v1.b}[4], [sp], #4
            (0x4C9F_0BFE, 64), // st4 {v30.4s, v31.4s, v0.4s, v1.4s}, [sp], #64
        ] {
            let mut core = InterpA64::with_context(CpuContext {
                pc: BASE_PC,
                sp: DATA_BASE,
                v: registers(),
                ..CpuContext::default()
            });
            let mut env = MemEnv::new();
            env.fault_addr = Some(DATA_BASE + bytes - 1);
            let halt = step_op(&mut core, &mut env, op);
            assert!(matches!(halt, HaltReason::MemoryFault { .. }), "{op:#010x}");
            assert_eq!(core.ctx().v, registers(), "{op:#010x}");
            assert_eq!(core.ctx().sp, DATA_BASE, "{op:#010x}");

            env.fault_addr = Some(DATA_BASE + bytes);
            let halt = step_op(&mut core, &mut env, op);
            assert_eq!(halt, HaltReason::StepComplete, "{op:#010x}");
            assert_eq!(core.ctx().sp, DATA_BASE + bytes, "{op:#010x}");
        }
    }
}
