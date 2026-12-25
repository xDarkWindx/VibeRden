//! Decoding and execution of A64 LL/SC exclusives, ordered loads/stores, and LSE atomics.

use std::sync::atomic::{Ordering, fence};

use viberden_types::addr::GuestVAddr;
use viberden_types::cpu::{CpuEnv, CpuMemoryFault, HaltReason, MemoryAccessKind};

use crate::core::{BlockOwner, ExclusiveReservation, ExecStep, InterpA64};
use crate::decode::{DecodeOutcome, DecodedInst, low_u8};
use crate::exec_ldst::MemWidth;

/// Pair width for `LDXP`/`STXP` and `CASP*` (64-bit = 2×32b, 128-bit = 2×64b).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PairWidth {
    W64,
    X128,
}

/// LSE atomic read-modify-write operation kind (`LDADD*`..`LDUMIN*`, `SWP*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LseOp {
    Add,
    Clr,
    Eor,
    Set,
    Smax,
    Smin,
    Umax,
    Umin,
    Swp,
}

/// Decoded A64 Exclusive, Ordered, or LSE Atomic instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AtomicInst {
    LoadExcl {
        width: MemWidth,
        rn: u8,
        rt: u8,
    },
    StoreExcl {
        width: MemWidth,
        rs: u8,
        rn: u8,
        rt: u8,
    },
    LoadExclPair {
        width: PairWidth,
        rn: u8,
        rt: u8,
        rt2: u8,
    },
    StoreExclPair {
        width: PairWidth,
        rs: u8,
        rn: u8,
        rt: u8,
        rt2: u8,
    },
    LoadOrdered {
        width: MemWidth,
        rn: u8,
        rt: u8,
    },
    StoreOrdered {
        width: MemWidth,
        rn: u8,
        rt: u8,
    },
    Cas {
        width: MemWidth,
        rs: u8,
        rn: u8,
        rt: u8,
    },
    Casp {
        width: PairWidth,
        rs: u8,
        rn: u8,
        rt: u8,
    },
    LseRmw {
        op: LseOp,
        width: MemWidth,
        rs: u8,
        rn: u8,
        rt: u8,
    },
}

const fn width_from_size(size: u32) -> MemWidth {
    match size {
        0b00 => MemWidth::B,
        0b01 => MemWidth::H,
        0b10 => MemWidth::W,
        _ => MemWidth::X,
    }
}

const fn width_bytes(width: MemWidth) -> u8 {
    match width {
        MemWidth::B => 1,
        MemWidth::H => 2,
        MemWidth::W => 4,
        MemWidth::X => 8,
    }
}

const fn pair_bytes(width: PairWidth) -> u8 {
    match width {
        PairWidth::W64 => 8,
        PairWidth::X128 => 16,
    }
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

const fn split_u128(val: u128) -> (u64, u64) {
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
    ] = val.to_le_bytes();
    (
        u64::from_le_bytes([b0, b1, b2, b3, b4, b5, b6, b7]),
        u64::from_le_bytes([b8, b9, b10, b11, b12, b13, b14, b15]),
    )
}

const fn join_u64(lo: u32, hi: u32) -> u64 {
    let [a0, a1, a2, a3] = lo.to_le_bytes();
    let [b0, b1, b2, b3] = hi.to_le_bytes();
    u64::from_le_bytes([a0, a1, a2, a3, b0, b1, b2, b3])
}

const fn join_u128(lo: u64, hi: u64) -> u128 {
    let [a0, a1, a2, a3, a4, a5, a6, a7] = lo.to_le_bytes();
    let [b0, b1, b2, b3, b4, b5, b6, b7] = hi.to_le_bytes();
    u128::from_le_bytes([
        a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3, b4, b5, b6, b7,
    ])
}

/// Decodes A64 Load/Store Exclusive, Ordered, `CAS*`, and `CASP*` (`bits[29:24] == 0b00_1000`).
pub(crate) const fn decode_exclusive_ordered(op: u32) -> DecodeOutcome {
    let size = (op >> 30) & 0x3;
    let o2 = ((op >> 23) & 1) != 0;
    let l_bit = ((op >> 22) & 1) != 0;
    let o1 = ((op >> 21) & 1) != 0;
    let rs = low_u8((op >> 16) & 0x1F);
    let rt2 = low_u8((op >> 10) & 0x1F);
    let rn = low_u8((op >> 5) & 0x1F);
    let rt = low_u8(op & 0x1F);

    let inst = match (o2, o1) {
        // Single LL/SC: LDXR / LDAXR / STXR / STLXR
        (false, false) => {
            if rt2 != 31 || (l_bit && rs != 31) {
                return DecodeOutcome::Undefined;
            }
            let width = width_from_size(size);
            if l_bit {
                AtomicInst::LoadExcl { width, rn, rt }
            } else {
                AtomicInst::StoreExcl { width, rs, rn, rt }
            }
        }
        // Pair LL/SC (size[1]==1) or CASP* (size[1]==0)
        (false, true) => {
            if (size & 0b10) == 0 {
                // CASP / CASPA / CASPL / CASPAL: Rt2 must be 31 and Rs/Rt must be even.
                if rt2 != 31 || (rs & 1) != 0 || (rt & 1) != 0 {
                    return DecodeOutcome::Undefined;
                }
                let width = if (size & 1) == 0 {
                    PairWidth::W64
                } else {
                    PairWidth::X128
                };
                AtomicInst::Casp { width, rs, rn, rt }
            } else {
                if l_bit && rs != 31 {
                    return DecodeOutcome::Undefined;
                }
                let width = if (size & 1) == 0 {
                    PairWidth::W64
                } else {
                    PairWidth::X128
                };
                if l_bit {
                    AtomicInst::LoadExclPair { width, rn, rt, rt2 }
                } else {
                    AtomicInst::StoreExclPair {
                        width,
                        rs,
                        rn,
                        rt,
                        rt2,
                    }
                }
            }
        }
        // Ordered non-exclusive: LDAR / LDLAR / STLR / STLLR
        (true, false) => {
            if rs != 31 || rt2 != 31 {
                return DecodeOutcome::Undefined;
            }
            let width = width_from_size(size);
            if l_bit {
                AtomicInst::LoadOrdered { width, rn, rt }
            } else {
                AtomicInst::StoreOrdered { width, rn, rt }
            }
        }
        // CAS / CASA / CASL / CASAL
        (true, true) => {
            if rt2 != 31 {
                return DecodeOutcome::Undefined;
            }
            AtomicInst::Cas {
                width: width_from_size(size),
                rs,
                rn,
                rt,
            }
        }
    };
    DecodeOutcome::Decoded(DecodedInst::Atomic(inst))
}

/// Decodes A64 LSE atomic memory ops and `LDAPR` (`bits[29:24]==0b11_1000, V=0, bit21=1, op2=0`).
pub(crate) const fn decode_lse_mem(op: u32) -> DecodeOutcome {
    let size = (op >> 30) & 0x3;
    let a_bit = ((op >> 23) & 1) != 0;
    let r_bit = ((op >> 22) & 1) != 0;
    let rs = low_u8((op >> 16) & 0x1F);
    let o3 = ((op >> 15) & 1) != 0;
    let opc = (op >> 12) & 0x7;
    let rn = low_u8((op >> 5) & 0x1F);
    let rt = low_u8(op & 0x1F);
    let width = width_from_size(size);

    if !o3 {
        let lse_op = match opc {
            0b000 => LseOp::Add,
            0b001 => LseOp::Clr,
            0b010 => LseOp::Eor,
            0b011 => LseOp::Set,
            0b100 => LseOp::Smax,
            0b101 => LseOp::Smin,
            0b110 => LseOp::Umax,
            _ => LseOp::Umin,
        };
        return DecodeOutcome::Decoded(DecodedInst::Atomic(AtomicInst::LseRmw {
            op: lse_op,
            width,
            rs,
            rn,
            rt,
        }));
    }

    if opc == 0b000 {
        return DecodeOutcome::Decoded(DecodedInst::Atomic(AtomicInst::LseRmw {
            op: LseOp::Swp,
            width,
            rs,
            rn,
            rt,
        }));
    }

    if opc == 0b100 && a_bit && !r_bit && rs == 31 {
        return DecodeOutcome::Decoded(DecodedInst::Atomic(AtomicInst::LoadOrdered {
            width,
            rn,
            rt,
        }));
    }

    DecodeOutcome::Undefined
}

fn check_align(
    pc: GuestVAddr,
    addr: GuestVAddr,
    size: u8,
    access: MemoryAccessKind,
) -> Result<(), HaltReason> {
    CpuMemoryFault::check_atomic(addr, u64::from(size), access)
        .map_err(|fault| HaltReason::MemoryFault { pc, fault })
}

/// Memory as the atomic instructions use it, with the reservation of the core that they run for.
pub(crate) trait ExclusiveMemory {
    type Env: CpuEnv;
    /// Memory for everything that is not exclusive.
    fn env(&mut self) -> &mut Self::Env;
    /// Reserves the `size` bytes at `addr` and reads them.
    fn load(&mut self, addr: GuestVAddr, size: u8) -> Result<u128, CpuMemoryFault>;
    /// Writes `value` if the reservation is on these bytes and they still are what was read, and
    /// says whether it did. The reservation is used up either way.
    fn store(&mut self, addr: GuestVAddr, size: u8, value: u128) -> Result<bool, CpuMemoryFault>;
    /// Ends the reservation.
    fn clear(&mut self);
}

/// With a reservation of the interpreter.
pub(crate) struct OwnReservation<'a, E> {
    pub(crate) env: &'a mut E,
    pub(crate) reservation: Option<ExclusiveReservation>,
}

impl<E: CpuEnv> ExclusiveMemory for OwnReservation<'_, E> {
    type Env = E;

    fn env(&mut self) -> &mut E {
        self.env
    }

    fn load(&mut self, addr: GuestVAddr, size: u8) -> Result<u128, CpuMemoryFault> {
        let expected = read_exclusive(self.env, addr, size)?;
        self.reservation = Some(ExclusiveReservation {
            addr,
            size,
            expected,
        });
        Ok(expected)
    }

    fn store(&mut self, addr: GuestVAddr, size: u8, value: u128) -> Result<bool, CpuMemoryFault> {
        let Some(held) = self.reservation else {
            return Ok(false);
        };
        if (held.addr, held.size) != (addr, size) {
            self.clear();
            return Ok(false);
        }
        let stored = write_exclusive(self.env, addr, size, value, held.expected)?;
        self.reservation = None;
        Ok(stored)
    }

    fn clear(&mut self) {
        self.reservation = None;
        self.env.clear_exclusive();
    }
}

/// With the reservation of the core that [`InterpA64::run_blocks`] runs for.
pub(crate) struct OwnersReservation<'a, E, O> {
    pub(crate) env: &'a mut E,
    pub(crate) owner: &'a mut O,
}

impl<E: CpuEnv, O: BlockOwner> ExclusiveMemory for OwnersReservation<'_, E, O> {
    type Env = E;

    fn env(&mut self) -> &mut E {
        self.env
    }

    fn load(&mut self, addr: GuestVAddr, size: u8) -> Result<u128, CpuMemoryFault> {
        self.owner.mark_exclusive(addr);
        let value = read_exclusive(self.env, addr, size);
        match value {
            Ok(value) => self.owner.keep_exclusive(value),
            Err(_) => self.owner.clear_exclusive(),
        }
        value
    }

    fn store(&mut self, addr: GuestVAddr, size: u8, value: u128) -> Result<bool, CpuMemoryFault> {
        let mut stored = Ok(false);
        self.owner.store_exclusive(addr, |expected| {
            stored = write_exclusive(self.env, addr, size, value, expected);
            stored == Ok(true)
        });
        stored
    }

    fn clear(&mut self) {
        self.owner.clear_exclusive();
        self.env.clear_exclusive();
    }
}

fn read_exclusive<E: CpuEnv>(
    env: &mut E,
    addr: GuestVAddr,
    size: u8,
) -> Result<u128, CpuMemoryFault> {
    match size {
        1 => env.read_exclusive_u8(addr).map(u128::from),
        2 => env.read_exclusive_u16(addr).map(u128::from),
        4 => env.read_exclusive_u32(addr).map(u128::from),
        8 => env.read_exclusive_u64(addr).map(u128::from),
        _ => env.read_exclusive_u128(addr),
    }
}

fn write_exclusive<E: CpuEnv>(
    env: &mut E,
    addr: GuestVAddr,
    size: u8,
    value: u128,
    expected: u128,
) -> Result<bool, CpuMemoryFault> {
    let ((new, _), (old, _)) = (split_u128(value), split_u128(expected));
    match size {
        1 => env.write_exclusive_u8(addr, low_u8_64(new), low_u8_64(old)),
        2 => env.write_exclusive_u16(addr, low_u16_64(new), low_u16_64(old)),
        4 => env.write_exclusive_u32(addr, low_u32_64(new), low_u32_64(old)),
        8 => env.write_exclusive_u64(addr, new, old),
        _ => env.write_exclusive_u128(addr, value, expected),
    }
}

/// The bytes of a pair of registers in memory.
const fn join_pair(width: PairWidth, first: u64, second: u64) -> u128 {
    match width {
        PairWidth::W64 => join_u128(join_u64(low_u32_64(first), low_u32_64(second)), 0),
        PairWidth::X128 => join_u128(first, second),
    }
}

const fn split_pair(width: PairWidth, value: u128) -> (u64, u64) {
    let (lo, hi) = split_u128(value);
    match width {
        PairWidth::W64 => (lo & 0xFFFF_FFFF, lo >> 32),
        PairWidth::X128 => (lo, hi),
    }
}

const fn mask_width(val: u64, width: MemWidth) -> u64 {
    match width {
        MemWidth::B => val & 0xFF,
        MemWidth::H => val & 0xFFFF,
        MemWidth::W => val & 0xFFFF_FFFF,
        MemWidth::X => val,
    }
}

fn apply_lse_op(op: LseOp, width: MemWidth, observed: u64, operand: u64) -> u64 {
    let obs = mask_width(observed, width);
    let opnd = mask_width(operand, width);
    let res = match op {
        LseOp::Add => obs.wrapping_add(opnd),
        LseOp::Clr => obs & !opnd,
        LseOp::Eor => obs ^ opnd,
        LseOp::Set => obs | opnd,
        LseOp::Swp => opnd,
        LseOp::Umax => obs.max(opnd),
        LseOp::Umin => obs.min(opnd),
        LseOp::Smax => signed_cmp_select(width, obs, opnd, true),
        LseOp::Smin => signed_cmp_select(width, obs, opnd, false),
    };
    mask_width(res, width)
}

fn signed_cmp_select(width: MemWidth, obs: u64, opnd: u64, take_max: bool) -> u64 {
    match width {
        MemWidth::B => {
            let a = i8::from_le_bytes([low_u8_64(obs)]);
            let b = i8::from_le_bytes([low_u8_64(opnd)]);
            u64::from(if take_max { a.max(b) } else { a.min(b) }.cast_unsigned())
        }
        MemWidth::H => {
            let a = i16::from_le_bytes(low_u16_64(obs).to_le_bytes());
            let b = i16::from_le_bytes(low_u16_64(opnd).to_le_bytes());
            u64::from(if take_max { a.max(b) } else { a.min(b) }.cast_unsigned())
        }
        MemWidth::W => {
            let a = i32::from_le_bytes(low_u32_64(obs).to_le_bytes());
            let b = i32::from_le_bytes(low_u32_64(opnd).to_le_bytes());
            u64::from(if take_max { a.max(b) } else { a.min(b) }.cast_unsigned())
        }
        MemWidth::X => {
            let a = obs.cast_signed();
            let b = opnd.cast_signed();
            if take_max { a.max(b) } else { a.min(b) }.cast_unsigned()
        }
    }
}

/// Executes a decoded Exclusive, Ordered, or LSE Atomic instruction.
pub(crate) fn execute<M: ExclusiveMemory>(
    core: &mut InterpA64,
    mem: &mut M,
    pc: GuestVAddr,
    inst: AtomicInst,
) -> Result<ExecStep, HaltReason> {
    let faulted = |fault| HaltReason::MemoryFault { pc, fault };
    let next_seq = GuestVAddr::new(pc.get().wrapping_add(4));
    match inst {
        AtomicInst::LoadExcl { width, rn, rt } => {
            let value = load_exclusive(core, mem, pc, rn, width_bytes(width))?;
            core.write_gpr_or_zr(rt, split_u128(value).0);
        }
        AtomicInst::LoadExclPair { width, rn, rt, rt2 } => {
            let value = load_exclusive(core, mem, pc, rn, pair_bytes(width))?;
            let (first, second) = split_pair(width, value);
            core.write_gpr_or_zr(rt, first);
            core.write_gpr_or_zr(rt2, second);
        }
        AtomicInst::StoreExcl { width, rs, rn, rt } => {
            let value = u128::from(core.read_gpr_or_zr(rt));
            store_exclusive(core, mem, pc, (rs, rn), width_bytes(width), value)?;
        }
        AtomicInst::StoreExclPair {
            width,
            rs,
            rn,
            rt,
            rt2,
        } => {
            let value = join_pair(width, core.read_gpr_or_zr(rt), core.read_gpr_or_zr(rt2));
            store_exclusive(core, mem, pc, (rs, rn), pair_bytes(width), value)?;
        }
        AtomicInst::LoadOrdered { width, rn, rt } => {
            let addr = GuestVAddr::new(core.read_gpr_or_sp(rn));
            check_align(pc, addr, width_bytes(width), MemoryAccessKind::Read)?;
            let env = mem.env();
            let val = match width {
                MemWidth::B => env.read_u8(addr).map(u64::from),
                MemWidth::H => env.read_u16(addr).map(u64::from),
                MemWidth::W => env.read_u32(addr).map(u64::from),
                MemWidth::X => env.read_u64(addr),
            }
            .map_err(faulted)?;
            fence(Ordering::Acquire);
            core.write_gpr_or_zr(rt, val);
        }
        AtomicInst::StoreOrdered { width, rn, rt } => {
            let addr = GuestVAddr::new(core.read_gpr_or_sp(rn));
            check_align(pc, addr, width_bytes(width), MemoryAccessKind::Write)?;
            let val = core.read_gpr_or_zr(rt);
            let env = mem.env();
            fence(Ordering::Release);
            match width {
                MemWidth::B => env.write_u8(addr, low_u8_64(val)),
                MemWidth::H => env.write_u16(addr, low_u16_64(val)),
                MemWidth::W => env.write_u32(addr, low_u32_64(val)),
                MemWidth::X => env.write_u64(addr, val),
            }
            .map_err(faulted)?;
            // A later ordered load may not be seen before this store.
            fence(Ordering::SeqCst);
        }
        AtomicInst::Cas { width, rs, rn, rt } => {
            let expected = mask_width(core.read_gpr_or_zr(rs), width).into();
            let desired = mask_width(core.read_gpr_or_zr(rt), width).into();
            let observed = exchange(core, mem, pc, rn, width_bytes(width), |observed| {
                if observed == expected {
                    desired
                } else {
                    observed
                }
            })?;
            core.write_gpr_or_zr(rs, split_u128(observed).0);
        }
        AtomicInst::Casp { width, rs, rn, rt } => {
            let pair = |core: &InterpA64, first: u8| {
                let second = core.read_gpr_or_zr(first.wrapping_add(1));
                join_pair(width, core.read_gpr_or_zr(first), second)
            };
            let (expected, desired) = (pair(core, rs), pair(core, rt));
            let observed = exchange(core, mem, pc, rn, pair_bytes(width), |observed| {
                if observed == expected {
                    desired
                } else {
                    observed
                }
            })?;
            let (first, second) = split_pair(width, observed);
            core.write_gpr_or_zr(rs, first);
            core.write_gpr_or_zr(rs.wrapping_add(1), second);
        }
        AtomicInst::LseRmw {
            op,
            width,
            rs,
            rn,
            rt,
        } => {
            let operand = core.read_gpr_or_zr(rs);
            let observed = exchange(core, mem, pc, rn, width_bytes(width), |observed| {
                apply_lse_op(op, width, split_u128(observed).0, operand).into()
            })?;
            core.write_gpr_or_zr(rt, split_u128(observed).0);
        }
    }
    Ok(ExecStep::NextPc(next_seq))
}

fn load_exclusive<M: ExclusiveMemory>(
    core: &InterpA64,
    mem: &mut M,
    pc: GuestVAddr,
    rn: u8,
    size: u8,
) -> Result<u128, HaltReason> {
    let addr = GuestVAddr::new(core.read_gpr_or_sp(rn));
    check_align(pc, addr, size, MemoryAccessKind::Read)?;
    let value = (mem.load(addr, size)).map_err(|fault| HaltReason::MemoryFault { pc, fault })?;
    // As `LDAXR`: more order than `LDXR` asks for, which costs nothing on this host.
    fence(Ordering::Acquire);
    Ok(value)
}

fn store_exclusive<M: ExclusiveMemory>(
    core: &mut InterpA64,
    mem: &mut M,
    pc: GuestVAddr,
    (rs, rn): (u8, u8),
    size: u8,
    value: u128,
) -> Result<(), HaltReason> {
    let addr = GuestVAddr::new(core.read_gpr_or_sp(rn));
    check_align(pc, addr, size, MemoryAccessKind::Write)?;
    fence(Ordering::Release);
    let stored =
        (mem.store(addr, size, value)).map_err(|fault| HaltReason::MemoryFault { pc, fault })?;
    core.write_gpr_or_zr(rs, u64::from(!stored));
    Ok(())
}

/// Puts what `replace` makes of the value in memory in its place, in one step for all cores, and
/// returns the old one. As an exclusive load and store that try again: the reservations of other
/// cores on these bytes end, and so does the one that this core had.
fn exchange<M: ExclusiveMemory>(
    core: &InterpA64,
    mem: &mut M,
    pc: GuestVAddr,
    rn: u8,
    size: u8,
    replace: impl Fn(u128) -> u128,
) -> Result<u128, HaltReason> {
    let addr = GuestVAddr::new(core.read_gpr_or_sp(rn));
    // The read comes first, so a fault is one of a read (as in DynarmicA64).
    check_align(pc, addr, size, MemoryAccessKind::Read)?;
    let result = loop {
        let attempt = (mem.load(addr, size))
            .and_then(|observed| Ok((observed, mem.store(addr, size, replace(observed))?)));
        match attempt {
            Ok((observed, true)) => break Ok(observed),
            Ok((_, false)) => {}
            Err(fault) => break Err(HaltReason::MemoryFault { pc, fault }),
        }
        if let Some(active) = core.active_interrupt() {
            break Err(HaltReason::Interrupt(active));
        }
    };
    mem.clear();
    result
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use viberden_types::addr::ByteLen;
    use viberden_types::cpu::{
        ActiveInterrupts, CpuContext, CpuCore, CpuInterruptHandle, DataCacheOp, InstructionCacheOp,
        InterruptMask, MemoryFaultKind,
    };

    use super::*;
    use crate::core::{BlockOwner, BlocksEnd};
    use crate::decode::decode_a64;

    const BASE_PC: GuestVAddr = GuestVAddr::new(0x0000_0008_0000_3000);
    const DATA_BASE: u64 = 0x0000_0008_0002_0000;
    const OP_CLREX: u32 = 0xD503_3F5F;

    struct AtomicEnv {
        code: HashMap<GuestVAddr, u32>,
        ram: HashMap<u64, u8>,
        phys_res: Option<(GuestVAddr, u8)>,
        fail_writes_left: u32,
        interrupt_on_retry: Option<(CpuInterruptHandle, InterruptMask)>,
        fault_read_addr: Option<u64>,
        fault_write_addr: Option<u64>,
        fault_dc: bool,
        read_excl_calls: u32,
        write_excl_calls: u32,
        clear_excl_calls: u32,
        dc_ops: Vec<(DataCacheOp, GuestVAddr)>,
        ic_ops: Vec<(InstructionCacheOp, GuestVAddr)>,
        ticks: u64,
        ticks_left: u64,
    }

    impl AtomicEnv {
        fn new() -> Self {
            Self {
                code: HashMap::new(),
                ram: HashMap::new(),
                phys_res: None,
                fail_writes_left: 0,
                interrupt_on_retry: None,
                fault_read_addr: None,
                fault_write_addr: None,
                fault_dc: false,
                read_excl_calls: 0,
                write_excl_calls: 0,
                clear_excl_calls: 0,
                dc_ops: Vec::new(),
                ic_ops: Vec::new(),
                ticks: 0,
                ticks_left: 100,
            }
        }

        fn put_bytes(&mut self, addr: u64, bytes: &[u8]) {
            for (idx, &b) in bytes.iter().enumerate() {
                let off = u64::try_from(idx).unwrap_or(0);
                self.ram.insert(addr.wrapping_add(off), b);
            }
        }

        fn read_bytes<const N: usize>(&self, addr: GuestVAddr) -> Result<[u8; N], CpuMemoryFault> {
            if self.fault_read_addr == Some(addr.get()) {
                return Err(CpuMemoryFault {
                    addr,
                    size: ByteLen::new(u64::try_from(N).unwrap_or(1)),
                    access: MemoryAccessKind::Read,
                    kind: MemoryFaultKind::Unmapped,
                });
            }
            let mut out = [0u8; N];
            for (idx, slot) in out.iter_mut().enumerate() {
                let off = u64::try_from(idx).unwrap_or(0);
                *slot = self
                    .ram
                    .get(&addr.get().wrapping_add(off))
                    .copied()
                    .unwrap_or(0);
            }
            Ok(out)
        }

        fn write_bytes<const N: usize>(
            &mut self,
            addr: GuestVAddr,
            bytes: [u8; N],
        ) -> Result<(), CpuMemoryFault> {
            if self.fault_write_addr == Some(addr.get()) {
                return Err(CpuMemoryFault {
                    addr,
                    size: ByteLen::new(u64::try_from(N).unwrap_or(1)),
                    access: MemoryAccessKind::Write,
                    kind: MemoryFaultKind::PermissionDenied,
                });
            }
            for (idx, b) in bytes.into_iter().enumerate() {
                let off = u64::try_from(idx).unwrap_or(0);
                self.ram.insert(addr.get().wrapping_add(off), b);
            }
            Ok(())
        }

        fn read_excl_bytes<const N: usize>(
            &mut self,
            addr: GuestVAddr,
        ) -> Result<[u8; N], CpuMemoryFault> {
            self.read_excl_calls = self.read_excl_calls.saturating_add(1);
            if self.read_excl_calls > 32 {
                return Err(CpuMemoryFault {
                    addr,
                    size: ByteLen::new(u64::try_from(N).unwrap_or(1)),
                    access: MemoryAccessKind::Read,
                    kind: MemoryFaultKind::Unmapped,
                });
            }
            let bytes = self.read_bytes::<N>(addr)?;
            self.phys_res = Some((addr, u8::try_from(N).unwrap_or(1)));
            Ok(bytes)
        }

        fn write_excl_bytes<const N: usize>(
            &mut self,
            addr: GuestVAddr,
            value: [u8; N],
            expected: [u8; N],
        ) -> Result<bool, CpuMemoryFault> {
            self.write_excl_calls = self.write_excl_calls.saturating_add(1);
            if self.write_excl_calls > 16 || self.fault_write_addr == Some(addr.get()) {
                return Err(CpuMemoryFault {
                    addr,
                    size: ByteLen::new(u64::try_from(N).unwrap_or(1)),
                    access: MemoryAccessKind::Write,
                    kind: MemoryFaultKind::PermissionDenied,
                });
            }
            if self.fail_writes_left > 0 {
                self.fail_writes_left = self.fail_writes_left.saturating_sub(1);
                if self.fail_writes_left == 0
                    && let Some((handle, mask)) = self.interrupt_on_retry.take()
                {
                    handle.request(mask);
                }
                self.phys_res = None;
                return Ok(false);
            }
            let current = self.read_bytes::<N>(addr)?;
            let valid =
                self.phys_res == Some((addr, u8::try_from(N).unwrap_or(1))) && current == expected;
            self.phys_res = None;
            if !valid {
                return Ok(false);
            }
            self.write_bytes(addr, value)?;
            Ok(true)
        }
    }

    impl CpuEnv for AtomicEnv {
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
        fn read_exclusive_u8(&mut self, addr: GuestVAddr) -> Result<u8, CpuMemoryFault> {
            Ok(self.read_excl_bytes::<1>(addr)?[0])
        }
        fn read_exclusive_u16(&mut self, addr: GuestVAddr) -> Result<u16, CpuMemoryFault> {
            Ok(u16::from_le_bytes(self.read_excl_bytes::<2>(addr)?))
        }
        fn read_exclusive_u32(&mut self, addr: GuestVAddr) -> Result<u32, CpuMemoryFault> {
            Ok(u32::from_le_bytes(self.read_excl_bytes::<4>(addr)?))
        }
        fn read_exclusive_u64(&mut self, addr: GuestVAddr) -> Result<u64, CpuMemoryFault> {
            Ok(u64::from_le_bytes(self.read_excl_bytes::<8>(addr)?))
        }
        fn read_exclusive_u128(&mut self, addr: GuestVAddr) -> Result<u128, CpuMemoryFault> {
            Ok(u128::from_le_bytes(self.read_excl_bytes::<16>(addr)?))
        }
        fn write_exclusive_u8(
            &mut self,
            addr: GuestVAddr,
            value: u8,
            expected: u8,
        ) -> Result<bool, CpuMemoryFault> {
            self.write_excl_bytes(addr, [value], [expected])
        }
        fn write_exclusive_u16(
            &mut self,
            addr: GuestVAddr,
            value: u16,
            expected: u16,
        ) -> Result<bool, CpuMemoryFault> {
            self.write_excl_bytes(addr, value.to_le_bytes(), expected.to_le_bytes())
        }
        fn write_exclusive_u32(
            &mut self,
            addr: GuestVAddr,
            value: u32,
            expected: u32,
        ) -> Result<bool, CpuMemoryFault> {
            self.write_excl_bytes(addr, value.to_le_bytes(), expected.to_le_bytes())
        }
        fn write_exclusive_u64(
            &mut self,
            addr: GuestVAddr,
            value: u64,
            expected: u64,
        ) -> Result<bool, CpuMemoryFault> {
            self.write_excl_bytes(addr, value.to_le_bytes(), expected.to_le_bytes())
        }
        fn write_exclusive_u128(
            &mut self,
            addr: GuestVAddr,
            value: u128,
            expected: u128,
        ) -> Result<bool, CpuMemoryFault> {
            self.write_excl_bytes(addr, value.to_le_bytes(), expected.to_le_bytes())
        }
        fn clear_exclusive(&mut self) {
            self.clear_excl_calls = self.clear_excl_calls.saturating_add(1);
            self.phys_res = None;
        }
        fn data_cache_op(
            &mut self,
            op: DataCacheOp,
            addr: GuestVAddr,
        ) -> Result<(), CpuMemoryFault> {
            self.dc_ops.push((op, addr));
            if self.fault_dc {
                return Err(CpuMemoryFault {
                    addr,
                    size: ByteLen::new(64),
                    access: MemoryAccessKind::Write,
                    kind: MemoryFaultKind::PermissionDenied,
                });
            }
            Ok(())
        }
        fn instruction_cache_op(&mut self, op: InstructionCacheOp, addr: GuestVAddr) {
            self.ic_ops.push((op, addr));
        }
        fn add_ticks(&mut self, ticks: u64) {
            self.ticks = self.ticks.saturating_add(ticks);
            self.ticks_left = self.ticks_left.saturating_sub(ticks);
        }
        fn ticks_remaining(&self) -> u64 {
            self.ticks_left
        }
        fn cntpct_el0(&self) -> u64 {
            0
        }
        fn cntfrq_el0(&self) -> u32 {
            19_200_000
        }
    }

    fn step_op(core: &mut InterpA64, env: &mut AtomicEnv, opcode: u32) -> HaltReason {
        let pc = core.ctx().pc;
        env.code.insert(pc, opcode);
        core.step(env)
    }

    macro_rules! enc_excl {
        ($size:expr, $o2:expr, $l:expr, $o1:expr, $rs:expr, $o0:expr, $rt2:expr, $rn:expr, $rt:expr) => {
            (($size as u32) << 30)
                | (0b00_1000u32 << 24)
                | (if $o2 { 1u32 << 23 } else { 0 })
                | (if $l { 1u32 << 22 } else { 0 })
                | (if $o1 { 1u32 << 21 } else { 0 })
                | ((($rs as u32) & 0x1F) << 16)
                | (if $o0 { 1u32 << 15 } else { 0 })
                | ((($rt2 as u32) & 0x1F) << 10)
                | ((($rn as u32) & 0x1F) << 5)
                | (($rt as u32) & 0x1F)
        };
    }

    macro_rules! enc_lse {
        ($size:expr, $a:expr, $r:expr, $rs:expr, $o3:expr, $opc:expr, $rn:expr, $rt:expr) => {
            (($size as u32) << 30)
                | (0b11_1000u32 << 24)
                | (if $a { 1u32 << 23 } else { 0 })
                | (if $r { 1u32 << 22 } else { 0 })
                | (1u32 << 21)
                | ((($rs as u32) & 0x1F) << 16)
                | (if $o3 { 1u32 << 15 } else { 0 })
                | ((($opc as u32) & 7) << 12)
                | ((($rn as u32) & 0x1F) << 5)
                | (($rt as u32) & 0x1F)
        };
    }

    const fn enc_sys_cache(crm: u32, rt: u8) -> u32 {
        0xD508_0000 | (3 << 16) | (7 << 12) | (crm << 8) | (1 << 5) | (rt as u32 & 0x1F)
    }

    #[test]
    fn llsc_single_all_widths_preservation_r1_and_clrex() {
        let mut core = InterpA64::with_context(CpuContext {
            pc: BASE_PC,
            ..CpuContext::default()
        });
        let mut env = AtomicEnv::new();
        core.ctx_mut().x[0] = DATA_BASE;

        // Test 8, 16, 32, 64-bit LDXR/LDAXR -> STXR/STLXR across StepComplete.
        env.put_bytes(DATA_BASE, &0x1122_3344_5566_7788u64.to_le_bytes());
        for (sz, expected_load, store_val) in [
            (0u32, 0x88u64, 0xAAu64),
            (1, 0x77AA, 0xBEEF),
            (2, 0x5566_BEEF, 0xCAFE_BABE),
            (3, 0x1122_3344_CAFE_BABE, 0x0102_0304_0506_0708),
        ] {
            let ldxr = enc_excl!(sz, false, true, false, 31, sz & 1 != 0, 31, 0, 1);
            let stxr = enc_excl!(sz, false, false, false, 2, sz & 1 != 0, 31, 0, 3);
            core.ctx_mut().x[1] = u64::MAX;
            core.ctx_mut().x[2] = 99;
            core.ctx_mut().x[3] = store_val;
            assert_eq!(step_op(&mut core, &mut env, ldxr), HaltReason::StepComplete);
            assert_eq!(core.ctx().x[1], expected_load);
            assert!(core.exclusive().is_some());

            // [R1] Interrupt preserves reservation; STXR still succeeds afterward.
            let handle = <InterpA64 as CpuCore<AtomicEnv>>::interrupt_handle(&core);
            handle.request(InterruptMask::IRQ);
            assert_eq!(
                core.step(&mut env),
                ActiveInterrupts::new(InterruptMask::IRQ)
                    .map_or(HaltReason::StepComplete, HaltReason::Interrupt)
            );
            assert_eq!(
                <InterpA64 as CpuCore<AtomicEnv>>::take_interrupt(&mut core, InterruptMask::IRQ),
                Ok(InterruptMask::IRQ)
            );
            assert!(core.exclusive().is_some());

            assert_eq!(step_op(&mut core, &mut env, stxr), HaltReason::StepComplete);
            assert_eq!(core.ctx().x[2], 0);
            assert!(core.exclusive().is_none());
        }
        assert_eq!(
            env.read_u64(GuestVAddr::new(DATA_BASE)),
            Ok(0x0102_0304_0506_0708)
        );

        // CLREX clears local + physical reservation -> STXR returns 1.
        let ldxr64 = enc_excl!(3, false, true, false, 31, false, 31, 0, 1);
        let stxr64 = enc_excl!(3, false, false, false, 2, false, 31, 0, 3);
        assert_eq!(
            step_op(&mut core, &mut env, ldxr64),
            HaltReason::StepComplete
        );
        assert_eq!(
            step_op(&mut core, &mut env, OP_CLREX),
            HaltReason::StepComplete
        );
        assert!(core.exclusive().is_none());
        assert_eq!(env.clear_excl_calls, 1);
        assert_eq!(
            step_op(&mut core, &mut env, stxr64),
            HaltReason::StepComplete
        );
        assert_eq!(core.ctx().x[2], 1);

        // clear_exclusive_state clears local + physical reservation -> STXR returns 1.
        assert_eq!(
            step_op(&mut core, &mut env, ldxr64),
            HaltReason::StepComplete
        );
        assert_eq!(core.clear_exclusive_state(&mut env), Ok(()));
        assert!(core.exclusive().is_none());
        assert_eq!(env.clear_excl_calls, 2);
        assert_eq!(
            step_op(&mut core, &mut env, stxr64),
            HaltReason::StepComplete
        );
        assert_eq!(core.ctx().x[2], 1);

        // Mismatched address or size clears reservation and returns 1.
        assert_eq!(
            step_op(&mut core, &mut env, ldxr64),
            HaltReason::StepComplete
        );
        let stxr32 = enc_excl!(2, false, false, false, 2, false, 31, 0, 3);
        assert_eq!(
            step_op(&mut core, &mut env, stxr32),
            HaltReason::StepComplete
        );
        assert_eq!(core.ctx().x[2], 1);
        assert!(core.exclusive().is_none());
        assert_eq!(env.clear_excl_calls, 3);
    }

    #[test]
    fn llsc_pair_64_and_128_bit_and_ticks_exhausted_preservation() {
        let mut core = InterpA64::with_context(CpuContext {
            pc: BASE_PC,
            ..CpuContext::default()
        });
        let mut env = AtomicEnv::new();
        core.ctx_mut().x[0] = DATA_BASE;
        env.put_bytes(DATA_BASE, &0xAAAA_BBBB_CCCC_DDDDu64.to_le_bytes());
        env.put_bytes(
            DATA_BASE.wrapping_add(8),
            &0x1111_2222_3333_4444u64.to_le_bytes(),
        );

        // 64-bit pair (2×32b): LDXP W1, W2, [X0] -> TicksExhausted -> STXP W3, W4, W5, [X0]
        let ldxp32 = enc_excl!(2, false, true, true, 31, false, 2, 0, 1);
        let stxp32 = enc_excl!(2, false, false, true, 3, true, 5, 0, 4);
        env.code.insert(BASE_PC, ldxp32);
        env.code
            .insert(GuestVAddr::new(BASE_PC.get().wrapping_add(4)), stxp32);
        env.ticks_left = 1;
        assert_eq!(core.run(&mut env), HaltReason::TicksExhausted);
        assert_eq!(core.ctx().x[1], 0xCCCC_DDDD);
        assert_eq!(core.ctx().x[2], 0xAAAA_BBBB);
        assert!(core.exclusive().is_some());

        core.ctx_mut().x[4] = 0xFFFF_0000_1234_5678;
        core.ctx_mut().x[5] = 0xFFFF_0000_9ABC_DEF0;
        env.ticks_left = 1;
        assert_eq!(core.run(&mut env), HaltReason::TicksExhausted);
        assert_eq!(core.ctx().x[3], 0);
        assert_eq!(
            env.read_u64(GuestVAddr::new(DATA_BASE)),
            Ok(0x9ABC_DEF0_1234_5678)
        );

        // 128-bit pair (2×64b): LDAXP X1, X2, [X0] -> STLXP W3, X4, X5, [X0]
        let ldaxp64 = enc_excl!(3, false, true, true, 31, true, 2, 0, 1);
        let stlxp64 = enc_excl!(3, false, false, true, 3, true, 5, 0, 4);
        assert_eq!(
            step_op(&mut core, &mut env, ldaxp64),
            HaltReason::StepComplete
        );
        assert_eq!(core.ctx().x[1], 0x9ABC_DEF0_1234_5678);
        assert_eq!(core.ctx().x[2], 0x1111_2222_3333_4444);

        core.ctx_mut().x[4] = 0xDEAD_BEEF_0000_0001;
        core.ctx_mut().x[5] = 0xCAFE_BABE_0000_0002;
        assert_eq!(
            step_op(&mut core, &mut env, stlxp64),
            HaltReason::StepComplete
        );
        assert_eq!(core.ctx().x[3], 0);
        assert_eq!(
            env.read_u128(GuestVAddr::new(DATA_BASE)),
            Ok(join_u128(0xDEAD_BEEF_0000_0001, 0xCAFE_BABE_0000_0002))
        );

        // STXP without reservation returns 1; mismatched addr or size clears reservation without calling write_exclusive.
        assert_eq!(
            step_op(&mut core, &mut env, stlxp64),
            HaltReason::StepComplete
        );
        assert_eq!(core.ctx().x[3], 1);
        assert_eq!(
            step_op(&mut core, &mut env, ldaxp64),
            HaltReason::StepComplete
        );
        let writes_before = env.write_excl_calls;
        let clears_before = env.clear_excl_calls;
        core.ctx_mut().x[0] = DATA_BASE.wrapping_add(16);
        assert_eq!(
            step_op(&mut core, &mut env, stlxp64),
            HaltReason::StepComplete
        );
        assert_eq!(core.ctx().x[3], 1);
        assert!(core.exclusive().is_none());
        assert_eq!(env.write_excl_calls, writes_before);
        assert_eq!(env.clear_excl_calls, clears_before.wrapping_add(1));

        // Mismatched size (LDXP 128b -> STXP 64b at same addr) also rejects without write_exclusive.
        core.ctx_mut().x[0] = DATA_BASE;
        assert_eq!(
            step_op(&mut core, &mut env, ldaxp64),
            HaltReason::StepComplete
        );
        assert_eq!(
            step_op(&mut core, &mut env, stxp32),
            HaltReason::StepComplete
        );
        assert_eq!(core.ctx().x[3], 1);
        assert!(core.exclusive().is_none());
        assert_eq!(env.write_excl_calls, writes_before);
        assert_eq!(env.clear_excl_calls, clears_before.wrapping_add(2));
    }

    #[test]
    fn an_access_across_sixteen_bytes_faults_before_env_and_preserves_reservation() {
        let mut core = InterpA64::with_context(CpuContext {
            pc: BASE_PC,
            ..CpuContext::default()
        });
        let mut env = AtomicEnv::new();
        core.ctx_mut().x[0] = DATA_BASE;
        // Establish an existing reservation at DATA_BASE.
        let ldxr64 = enc_excl!(3, false, true, false, 31, false, 31, 0, 1);
        assert_eq!(
            step_op(&mut core, &mut env, ldxr64),
            HaltReason::StepComplete
        );
        let saved_res = core.exclusive();
        assert!(saved_res.is_some());

        let reads_before = env.read_excl_calls;
        let writes_before = env.write_excl_calls;

        // The last bytes are in the next block of 16.
        for (addr, op, expected_size, expected_access) in [
            (
                DATA_BASE.wrapping_add(15),
                enc_excl!(1, false, true, false, 31, false, 31, 0, 1),
                2u64,
                MemoryAccessKind::Read,
            ),
            (
                DATA_BASE.wrapping_add(13),
                enc_excl!(2, false, false, false, 2, false, 31, 0, 1),
                4,
                MemoryAccessKind::Write,
            ),
            (
                DATA_BASE.wrapping_add(9),
                enc_excl!(2, false, true, true, 31, false, 2, 0, 1),
                8,
                MemoryAccessKind::Read,
            ),
            (
                DATA_BASE.wrapping_add(8),
                enc_excl!(3, false, false, true, 3, false, 2, 0, 1),
                16,
                MemoryAccessKind::Write,
            ),
            (
                DATA_BASE.wrapping_add(13),
                enc_excl!(2, true, false, false, 31, true, 31, 0, 1), // STLR 32b
                4,
                MemoryAccessKind::Write,
            ),
            (
                DATA_BASE.wrapping_add(9),
                enc_excl!(3, true, true, true, 2, false, 31, 0, 1), // CAS 64b
                8,
                MemoryAccessKind::Read,
            ),
            (
                DATA_BASE.wrapping_add(8),
                enc_excl!(1, false, true, true, 2, false, 31, 0, 4), // CASP 128b
                16,
                MemoryAccessKind::Read,
            ),
            (
                DATA_BASE.wrapping_add(9),
                enc_lse!(3, false, false, 1, true, 0, 0, 2), // SWP 64b
                8,
                MemoryAccessKind::Read,
            ),
            (
                DATA_BASE.wrapping_add(13),
                enc_lse!(2, false, false, 1, false, 0, 0, 2), // LDADD 32b
                4,
                MemoryAccessKind::Read,
            ),
        ] {
            core.ctx_mut().x[0] = addr;
            let pc_before = core.ctx().pc;
            assert_eq!(
                step_op(&mut core, &mut env, op),
                HaltReason::MemoryFault {
                    pc: pc_before,
                    fault: CpuMemoryFault {
                        addr: GuestVAddr::new(addr),
                        size: ByteLen::new(expected_size),
                        access: expected_access,
                        kind: MemoryFaultKind::Alignment,
                    },
                }
            );
            assert_eq!(core.ctx().pc, pc_before);
            assert_eq!(core.exclusive(), saved_res);
        }
        assert_eq!(env.read_excl_calls, reads_before);
        assert_eq!(env.write_excl_calls, writes_before);
        assert!(env.ram.is_empty());
    }

    #[test]
    fn an_ldadd_across_sixteen_bytes_faults_as_read_with_zero_writes() {
        let mut core = InterpA64::with_context(CpuContext {
            pc: BASE_PC,
            ..CpuContext::default()
        });
        let mut env = AtomicEnv::new();
        core.ctx_mut().x[0] = 0x55;
        core.ctx_mut().x[1] = 0x2009;
        core.ctx_mut().x[2] = 0xDEAD_BEEF;
        // LDADD X0, X2, [X1] (0xf820_0022) at 0x2009.
        let op_ldadd_repro: u32 = 0xf820_0022;
        assert_eq!(
            step_op(&mut core, &mut env, op_ldadd_repro),
            HaltReason::MemoryFault {
                pc: BASE_PC,
                fault: CpuMemoryFault {
                    addr: GuestVAddr::new(0x2009),
                    size: ByteLen::new(8),
                    access: MemoryAccessKind::Read,
                    kind: MemoryFaultKind::Alignment,
                },
            }
        );
        assert_eq!(core.ctx().pc, BASE_PC);
        assert_eq!(core.ctx().x[2], 0xDEAD_BEEF);
        assert_eq!(env.read_excl_calls, 0);
        assert_eq!(env.write_excl_calls, 0);
        assert!(env.ram.is_empty());
    }

    #[test]
    fn an_access_within_sixteen_bytes_need_not_be_aligned() {
        let data = DATA_BASE + 3;
        let old = 0x8877_6655_4433_2211_u64;
        // The bytes in memory, those left in x2, and those after it.
        for (name, op, bytes, x2, x6) in [
            // ldadd w0, w2, [x1]
            ("ldadd", 0xB820_0022_u32, old + 5, old & 0xFFFF_FFFF, 0),
            // swp x0, x2, [x1]
            ("swp", 0xF820_8022, 5, old, 0),
            // cas x6, x0, [x1]: compares with x6, which is not there
            ("cas", 0xC8A6_7C20, old, 0, old),
            // ldar x2, [x1]
            ("ldar", 0xC8DF_FC22, old, old, 0),
            // ldaprb w2, [x1]
            ("ldaprb", 0x38BF_C022, old, old & 0xFF, 0),
            // stlr w0, [x1]
            ("stlr", 0x889F_FC20, (old >> 32 << 32) | 5, 0, 0),
            // ldxr x2, [x1]
            ("ldxr", 0xC85F_7C22, old, old, 0),
        ] {
            let mut core = InterpA64::with_context(CpuContext {
                pc: BASE_PC,
                ..CpuContext::default()
            });
            let mut env = AtomicEnv::new();
            env.put_bytes(data, &old.to_le_bytes());
            core.ctx_mut().x[0] = 5;
            core.ctx_mut().x[1] = data;
            let halt = step_op(&mut core, &mut env, op);
            assert_eq!(halt, HaltReason::StepComplete, "{name}");
            assert_eq!(env.read_u64(GuestVAddr::new(data)), Ok(bytes), "{name}");
            assert_eq!((core.ctx().x[2], core.ctx().x[6]), (x2, x6), "{name}");
            if name == "ldxr" {
                // stxr w4, x0, [x1]
                let halt = step_op(&mut core, &mut env, 0xC804_7C20);
                assert_eq!(halt, HaltReason::StepComplete);
                assert_eq!(core.ctx().x[4], 0);
                assert_eq!(env.read_u64(GuestVAddr::new(data)), Ok(5));
            }
        }
    }

    #[test]
    fn atomic_rmw_and_cas_read_fault_clears_local_exclusive() {
        let mut core = InterpA64::with_context(CpuContext {
            pc: BASE_PC,
            ..CpuContext::default()
        });
        let mut env = AtomicEnv::new();
        let fault_addr = DATA_BASE.wrapping_add(0x100);
        let ldxr64 = enc_excl!(3, false, true, false, 31, false, 31, 0, 1);

        let ops = [
            (
                enc_excl!(3, true, true, true, 2, false, 31, 9, 3), // CAS 64b [X9]
                8u64,
            ),
            (
                enc_excl!(0, false, true, true, 2, false, 31, 9, 4), // CASP 64b [X9]
                8u64,
            ),
            (
                enc_excl!(1, false, true, true, 2, false, 31, 9, 4), // CASP 128b [X9]
                16u64,
            ),
            (
                enc_lse!(3, false, false, 1, false, 0, 9, 2), // LDADD 64b [X9]
                8u64,
            ),
        ];

        for (op, expected_size) in ops {
            core.ctx_mut().x[0] = DATA_BASE;
            core.ctx_mut().x[9] = fault_addr;
            env.fault_read_addr = None;
            assert_eq!(
                step_op(&mut core, &mut env, ldxr64),
                HaltReason::StepComplete
            );
            assert!(core.exclusive().is_some());

            env.fault_read_addr = Some(fault_addr);
            let pc_before = core.ctx().pc;
            assert_eq!(
                step_op(&mut core, &mut env, op),
                HaltReason::MemoryFault {
                    pc: pc_before,
                    fault: CpuMemoryFault {
                        addr: GuestVAddr::new(fault_addr),
                        size: ByteLen::new(expected_size),
                        access: MemoryAccessKind::Read,
                        kind: MemoryFaultKind::Unmapped,
                    },
                }
            );
            assert_eq!(core.ctx().pc, pc_before);
            assert!(core.exclusive().is_none());
        }
    }

    #[test]
    fn ordered_ldar_stlr_ldapr_all_widths() {
        let mut core = InterpA64::with_context(CpuContext {
            pc: BASE_PC,
            ..CpuContext::default()
        });
        let mut env = AtomicEnv::new();
        core.ctx_mut().x[0] = DATA_BASE;
        core.ctx_mut().x[1] = 0x1122_3344_5566_7788;

        for (sz, expected) in [
            (0u32, 0x88u64),
            (1, 0x7788),
            (2, 0x5566_7788),
            (3, 0x1122_3344_5566_7788),
        ] {
            let stlr = enc_excl!(sz, true, false, false, 31, true, 31, 0, 1);
            let ldar = enc_excl!(sz, true, true, false, 31, true, 31, 0, 2);
            let op_ldapr = enc_lse!(sz, true, false, 31, true, 4, 0, 3);
            assert_eq!(step_op(&mut core, &mut env, stlr), HaltReason::StepComplete);
            core.ctx_mut().x[2] = u64::MAX;
            core.ctx_mut().x[3] = u64::MAX;
            assert_eq!(step_op(&mut core, &mut env, ldar), HaltReason::StepComplete);
            assert_eq!(
                step_op(&mut core, &mut env, op_ldapr),
                HaltReason::StepComplete
            );
            assert_eq!(core.ctx().x[2], expected);
            assert_eq!(core.ctx().x[3], expected);
        }
    }

    #[test]
    fn lse_cas_and_casp_match_and_mismatch() {
        let mut core = InterpA64::with_context(CpuContext {
            pc: BASE_PC,
            ..CpuContext::default()
        });
        let mut env = AtomicEnv::new();
        core.ctx_mut().x[0] = DATA_BASE;

        // CAS 8/16/32/64-bit: mismatch then match.
        env.put_bytes(DATA_BASE, &0x1122_3344_5566_7788u64.to_le_bytes());
        for (sz, cur, wrong, next) in [
            (0u32, 0x88u64, 0x00u64, 0x99u64),
            (1, 0x7799, 0x1111, 0xBEEF),
            (2, 0x5566_BEEF, 0x2222_2222, 0xCAFE_BABE),
            (3, 0x1122_3344_CAFE_BABE, 0x3333, 0x0102_0304_0506_0708),
        ] {
            let cas = enc_excl!(sz, true, true, true, 2, true, 31, 0, 3);
            core.ctx_mut().x[2] = wrong;
            core.ctx_mut().x[3] = next;
            assert_eq!(step_op(&mut core, &mut env, cas), HaltReason::StepComplete);
            assert_eq!(core.ctx().x[2], cur);
            // Retry with observed cur -> succeeds and stores next.
            assert_eq!(step_op(&mut core, &mut env, cas), HaltReason::StepComplete);
            assert_eq!(core.ctx().x[2], cur);
        }
        assert_eq!(
            env.read_u64(GuestVAddr::new(DATA_BASE)),
            Ok(0x0102_0304_0506_0708)
        );

        // CASP 64-bit (2×32b): mismatch (RAM unchanged!) then match (using non-zero Rn=9, X0 != DATA_BASE).
        core.ctx_mut().x[0] = DATA_BASE.wrapping_add(0x400);
        core.ctx_mut().x[9] = DATA_BASE;
        let casp32 = enc_excl!(0, false, true, true, 2, true, 31, 9, 4);
        core.ctx_mut().x[2] = 0;
        core.ctx_mut().x[3] = 0;
        core.ctx_mut().x[4] = 0xAAAA_BBBB;
        core.ctx_mut().x[5] = 0xCCCC_DDDD;
        assert_eq!(
            step_op(&mut core, &mut env, casp32),
            HaltReason::StepComplete
        );
        assert_eq!(core.ctx().x[2], 0x0506_0708);
        assert_eq!(core.ctx().x[3], 0x0102_0304);
        assert_eq!(
            env.read_u64(GuestVAddr::new(DATA_BASE)),
            Ok(0x0102_0304_0506_0708)
        );
        assert_eq!(
            step_op(&mut core, &mut env, casp32),
            HaltReason::StepComplete
        );
        assert_eq!(
            env.read_u64(GuestVAddr::new(DATA_BASE)),
            Ok(0xCCCC_DDDD_AAAA_BBBB)
        );

        // CASP 128-bit (2×64b): mismatch (RAM unchanged!) then match.
        env.put_bytes(
            DATA_BASE.wrapping_add(8),
            &0x7777_8888_9999_0000u64.to_le_bytes(),
        );
        let casp64 = enc_excl!(1, false, true, true, 2, true, 31, 9, 4);
        core.ctx_mut().x[2] = 0;
        core.ctx_mut().x[3] = 0;
        core.ctx_mut().x[4] = 0x1111_1111_1111_1111;
        core.ctx_mut().x[5] = 0x2222_2222_2222_2222;
        assert_eq!(
            step_op(&mut core, &mut env, casp64),
            HaltReason::StepComplete
        );
        assert_eq!(core.ctx().x[2], 0xCCCC_DDDD_AAAA_BBBB);
        assert_eq!(core.ctx().x[3], 0x7777_8888_9999_0000);
        assert_eq!(
            env.read_u128(GuestVAddr::new(DATA_BASE)),
            Ok(join_u128(0xCCCC_DDDD_AAAA_BBBB, 0x7777_8888_9999_0000))
        );
        assert_eq!(
            step_op(&mut core, &mut env, casp64),
            HaltReason::StepComplete
        );
        assert_eq!(
            env.read_u128(GuestVAddr::new(DATA_BASE)),
            Ok(join_u128(0x1111_1111_1111_1111, 0x2222_2222_2222_2222))
        );
    }

    #[test]
    fn lse_rmw_all_ops_signed_unsigned_and_st_alias() {
        let mut core = InterpA64::with_context(CpuContext {
            pc: BASE_PC,
            ..CpuContext::default()
        });
        let mut env = AtomicEnv::new();
        core.ctx_mut().x[0] = DATA_BASE;

        // 8-bit signed/unsigned max/min: 0x80 (-128 / 128u) vs 0x01 (+1)
        env.put_bytes(DATA_BASE, &[0x80]);
        core.ctx_mut().x[1] = 0x01;
        // LDSMAXB -> max(-128, 1) = 1; Rt gets 0x80 (zero-extended!)
        assert_eq!(
            step_op(
                &mut core,
                &mut env,
                enc_lse!(0, false, false, 1, false, 4, 0, 2)
            ),
            HaltReason::StepComplete
        );
        assert_eq!(core.ctx().x[2], 0x80);
        assert_eq!(env.read_u8(GuestVAddr::new(DATA_BASE)), Ok(0x01));

        // LDSMINB with 0x80 -> min(1, -128) = -128 (0x80)
        core.ctx_mut().x[1] = 0x80;
        assert_eq!(
            step_op(
                &mut core,
                &mut env,
                enc_lse!(0, false, false, 1, false, 5, 0, 2)
            ),
            HaltReason::StepComplete
        );
        assert_eq!(core.ctx().x[2], 0x01);
        assert_eq!(env.read_u8(GuestVAddr::new(DATA_BASE)), Ok(0x80));

        // LDUMAXB with 0x01 -> max(128u, 1u) = 128 (0x80); LDUMINB with 0x01 -> 1
        core.ctx_mut().x[1] = 0x01;
        assert_eq!(
            step_op(
                &mut core,
                &mut env,
                enc_lse!(0, false, false, 1, false, 6, 0, 2)
            ),
            HaltReason::StepComplete
        );
        assert_eq!(env.read_u8(GuestVAddr::new(DATA_BASE)), Ok(0x80));
        assert_eq!(
            step_op(
                &mut core,
                &mut env,
                enc_lse!(0, false, false, 1, false, 7, 0, 2)
            ),
            HaltReason::StepComplete
        );
        assert_eq!(env.read_u8(GuestVAddr::new(DATA_BASE)), Ok(0x01));

        // 16-bit & 32-bit & 64-bit LDSMAX/LDSMIN
        env.put_bytes(DATA_BASE, &0x8000u16.to_le_bytes());
        core.ctx_mut().x[1] = 0x0002;
        assert_eq!(
            step_op(
                &mut core,
                &mut env,
                enc_lse!(1, false, false, 1, false, 4, 0, 2)
            ),
            HaltReason::StepComplete
        );
        assert_eq!(env.read_u16(GuestVAddr::new(DATA_BASE)), Ok(0x0002));

        env.put_bytes(DATA_BASE, &0x8000_0000u32.to_le_bytes());
        core.ctx_mut().x[1] = 0x0000_0003;
        assert_eq!(
            step_op(
                &mut core,
                &mut env,
                enc_lse!(2, false, false, 1, false, 4, 0, 2)
            ),
            HaltReason::StepComplete
        );
        // LDSMAX with two positive values distinguishes Smax from Umin (5 vs 10 -> 10), using Rn=9 (X0 != DATA_BASE).
        env.put_bytes(DATA_BASE, &5u32.to_le_bytes());
        core.ctx_mut().x[0] = DATA_BASE.wrapping_add(0x400);
        core.ctx_mut().x[1] = 10;
        core.ctx_mut().x[9] = DATA_BASE;
        assert_eq!(
            step_op(
                &mut core,
                &mut env,
                enc_lse!(2, false, false, 1, false, 4, 9, 2)
            ),
            HaltReason::StepComplete
        );
        assert_eq!(core.ctx().x[2], 5);
        assert_eq!(env.read_u32(GuestVAddr::new(DATA_BASE)), Ok(10));
    }

    #[test]
    fn lse_rmw_add_logic_swp_and_st_alias() {
        let mut core = InterpA64::with_context(CpuContext {
            pc: BASE_PC,
            ..CpuContext::default()
        });
        let mut env = AtomicEnv::new();
        core.ctx_mut().x[0] = DATA_BASE;

        // 64-bit LDADD, LDSET (overlapping bits), LDCLR, LDEOR, SWP, LDSMIN, and STADD alias (Rt=31)
        env.put_bytes(DATA_BASE, &10u64.to_le_bytes());
        core.ctx_mut().x[1] = 5;
        assert_eq!(
            step_op(
                &mut core,
                &mut env,
                enc_lse!(3, true, true, 1, false, 0, 0, 2)
            ), // LDADDAL
            HaltReason::StepComplete
        );
        assert_eq!(core.ctx().x[2], 10);
        assert_eq!(env.read_u64(GuestVAddr::new(DATA_BASE)), Ok(15));

        core.ctx_mut().x[1] = 0xF1;
        assert_eq!(
            step_op(
                &mut core,
                &mut env,
                enc_lse!(3, false, false, 1, false, 3, 0, 2)
            ), // LDSET (0x0F | 0xF1 = 0xFF, != 0x0F ^ 0xF1)
            HaltReason::StepComplete
        );
        assert_eq!(env.read_u64(GuestVAddr::new(DATA_BASE)), Ok(0xFF));

        core.ctx_mut().x[1] = 0x0F;
        assert_eq!(
            step_op(
                &mut core,
                &mut env,
                enc_lse!(3, false, false, 1, false, 1, 0, 2)
            ), // LDCLR
            HaltReason::StepComplete
        );
        assert_eq!(env.read_u64(GuestVAddr::new(DATA_BASE)), Ok(0xF0));

        core.ctx_mut().x[1] = 0xAA;
        assert_eq!(
            step_op(
                &mut core,
                &mut env,
                enc_lse!(3, false, false, 1, false, 2, 0, 2)
            ), // LDEOR
            HaltReason::StepComplete
        );
        assert_eq!(env.read_u64(GuestVAddr::new(DATA_BASE)), Ok(0x5A));

        core.ctx_mut().x[1] = 0xDEAD_BEEF;
        assert_eq!(
            step_op(
                &mut core,
                &mut env,
                enc_lse!(3, true, true, 1, true, 0, 0, 2)
            ), // SWPAL
            HaltReason::StepComplete
        );
        assert_eq!(core.ctx().x[2], 0x5A);
        assert_eq!(env.read_u64(GuestVAddr::new(DATA_BASE)), Ok(0xDEAD_BEEF));

        // 64-bit LDSMIN with negative value (i64::MIN)
        core.ctx_mut().x[1] = i64::MIN.cast_unsigned();
        assert_eq!(
            step_op(
                &mut core,
                &mut env,
                enc_lse!(3, false, false, 1, false, 5, 0, 31)
            ), // STSMIN
            HaltReason::StepComplete
        );
        assert_eq!(
            env.read_u64(GuestVAddr::new(DATA_BASE)),
            Ok(i64::MIN.cast_unsigned())
        );
    }

    #[test]
    fn lse_retry_d7_succeeds_without_exiting_step_and_interrupt_aborts_cleanly() {
        let mut core = InterpA64::with_context(CpuContext {
            pc: BASE_PC,
            ..CpuContext::default()
        });
        let mut env = AtomicEnv::new();
        core.ctx_mut().x[0] = DATA_BASE;
        env.put_bytes(DATA_BASE, &100u64.to_le_bytes());

        // [D7] LDADD retries twice internally on Ok(false) and commits on 3rd attempt in 1 step().
        env.fail_writes_left = 2;
        core.ctx_mut().x[1] = 7;
        let ldadd64 = enc_lse!(3, false, false, 1, false, 0, 0, 2);
        assert_eq!(
            step_op(&mut core, &mut env, ldadd64),
            HaltReason::StepComplete
        );
        assert_eq!(env.read_excl_calls, 3);
        assert_eq!(env.write_excl_calls, 3);
        assert_eq!(core.ctx().x[2], 100);
        assert_eq!(env.read_u64(GuestVAddr::new(DATA_BASE)), Ok(107));
        assert_eq!(env.ticks, 1);

        // [B1] Interrupt arriving during retry loop aborts cleanly: PC unchanged, 0 ticks, regs/RAM unchanged.
        let pc_before = core.ctx().pc;
        let handle = <InterpA64 as CpuCore<AtomicEnv>>::interrupt_handle(&core);
        env.fail_writes_left = 2;
        env.interrupt_on_retry = Some((handle, InterruptMask::PAUSE));
        core.ctx_mut().x[2] = 0xBEEF;
        assert_eq!(
            step_op(&mut core, &mut env, ldadd64),
            ActiveInterrupts::new(InterruptMask::PAUSE)
                .map_or(HaltReason::StepComplete, HaltReason::Interrupt)
        );
        assert_eq!(core.ctx().pc, pc_before);
        assert_eq!(core.ctx().x[2], 0xBEEF);
        assert_eq!(env.read_u64(GuestVAddr::new(DATA_BASE)), Ok(107));
        assert_eq!(env.ticks, 1);

        // Same interrupt-on-retry abort for CAS and CASP.
        let handle2 = <InterpA64 as CpuCore<AtomicEnv>>::interrupt_handle(&core);
        handle2.clear_pause();
        env.fail_writes_left = 1;
        env.interrupt_on_retry = Some((handle2, InterruptMask::IRQ));
        core.ctx_mut().x[2] = 107;
        core.ctx_mut().x[3] = 200;
        let cas64 = enc_excl!(3, true, true, true, 2, true, 31, 0, 3);
        assert_eq!(
            step_op(&mut core, &mut env, cas64),
            ActiveInterrupts::new(InterruptMask::IRQ)
                .map_or(HaltReason::StepComplete, HaltReason::Interrupt)
        );
        assert_eq!(core.ctx().pc, pc_before);
        assert_eq!(env.read_u64(GuestVAddr::new(DATA_BASE)), Ok(107));
        assert_eq!(
            <InterpA64 as CpuCore<AtomicEnv>>::take_interrupt(&mut core, InterruptMask::IRQ),
            Ok(InterruptMask::IRQ)
        );

        let handle3 = <InterpA64 as CpuCore<AtomicEnv>>::interrupt_handle(&core);
        env.fail_writes_left = 1;
        env.interrupt_on_retry = Some((handle3, InterruptMask::STOP));
        let op_casp_128 = enc_excl!(1, false, true, true, 2, true, 31, 0, 4);
        assert_eq!(
            step_op(&mut core, &mut env, op_casp_128),
            ActiveInterrupts::new(InterruptMask::STOP)
                .map_or(HaltReason::StepComplete, HaltReason::Interrupt)
        );
        assert_eq!(core.ctx().pc, pc_before);
        assert_eq!(env.ticks, 1);
    }

    #[test]
    fn cache_ops_dc_zva_cvac_cvau_cvap_civac_and_ic_ivau() {
        let mut core = InterpA64::with_context(CpuContext {
            pc: BASE_PC,
            ..CpuContext::default()
        });
        let mut env = AtomicEnv::new();
        core.ctx_mut().x[5] = DATA_BASE.wrapping_add(0x40);

        for crm in [4u32, 10, 11, 12, 14, 5] {
            assert_eq!(
                step_op(&mut core, &mut env, enc_sys_cache(crm, 5)),
                HaltReason::StepComplete
            );
        }

        let target = GuestVAddr::new(DATA_BASE.wrapping_add(0x40));
        assert_eq!(
            env.dc_ops,
            vec![
                (DataCacheOp::ZeroByVa, target),
                (DataCacheOp::CleanByVaToPoC, target),
                (DataCacheOp::CleanByVaToPoU, target),
                (DataCacheOp::CleanByVaToPoP, target),
                (DataCacheOp::CleanAndInvalidateByVaToPoC, target),
            ]
        );
        assert_eq!(
            env.ic_ops,
            vec![(InstructionCacheOp::InvalidateByVaToPoU, target)]
        );

        // DC ZVA fault preserves PC and adds 0 ticks.
        let pc_before = core.ctx().pc;
        let ticks_before = env.ticks;
        env.fault_dc = true;
        assert_eq!(
            step_op(&mut core, &mut env, enc_sys_cache(4, 5)),
            HaltReason::MemoryFault {
                pc: pc_before,
                fault: CpuMemoryFault {
                    addr: target,
                    size: ByteLen::new(64),
                    access: MemoryAccessKind::Write,
                    kind: MemoryFaultKind::PermissionDenied,
                },
            }
        );
        assert_eq!(core.ctx().pc, pc_before);
        assert_eq!(env.ticks, ticks_before);
    }

    #[test]
    fn decode_atomic_undefined_edge_cases() {
        // LDXR with rs != 31 or rt2 != 31 -> Undefined; STXR with rt2 != 31 -> Undefined
        assert_eq!(
            decode_a64(enc_excl!(3, false, true, false, 0, false, 31, 0, 1)),
            DecodeOutcome::Undefined
        );
        assert_eq!(
            decode_a64(enc_excl!(3, false, true, false, 31, false, 0, 0, 1)),
            DecodeOutcome::Undefined
        );
        assert_eq!(
            decode_a64(enc_excl!(3, false, false, false, 2, false, 0, 0, 1)),
            DecodeOutcome::Undefined
        );
        // LDXP with rs != 31 -> Undefined
        assert_eq!(
            decode_a64(enc_excl!(3, false, true, true, 1, false, 2, 0, 1)),
            DecodeOutcome::Undefined
        );
        // CASP with rt2 != 31, odd rs, or odd rt -> Undefined
        assert_eq!(
            decode_a64(enc_excl!(1, false, true, true, 2, false, 0, 0, 4)),
            DecodeOutcome::Undefined
        );
        assert_eq!(
            decode_a64(enc_excl!(1, false, true, true, 3, false, 31, 0, 4)),
            DecodeOutcome::Undefined
        );
        assert_eq!(
            decode_a64(enc_excl!(1, false, true, true, 2, false, 31, 0, 5)),
            DecodeOutcome::Undefined
        );
        // LDAR/STLR with rs != 31 or rt2 != 31 -> Undefined; CAS with rt2 != 31 -> Undefined
        assert_eq!(
            decode_a64(enc_excl!(3, true, true, false, 0, true, 31, 0, 1)),
            DecodeOutcome::Undefined
        );
        assert_eq!(
            decode_a64(enc_excl!(3, true, false, false, 31, true, 0, 0, 1)),
            DecodeOutcome::Undefined
        );
        assert_eq!(
            decode_a64(enc_excl!(3, true, true, true, 2, true, 0, 0, 1)),
            DecodeOutcome::Undefined
        );
        // LSE o3=1 invalid opc / bad LDAPR fields -> Undefined
        assert_eq!(
            decode_a64(enc_lse!(3, false, false, 1, true, 1, 0, 2)),
            DecodeOutcome::Undefined
        );
        assert_eq!(
            decode_a64(enc_lse!(3, false, false, 31, true, 4, 0, 2)), // A=0
            DecodeOutcome::Undefined
        );
        assert_eq!(
            decode_a64(enc_lse!(3, true, true, 31, true, 4, 0, 2)), // R=1
            DecodeOutcome::Undefined
        );
        assert_eq!(
            decode_a64(enc_lse!(3, true, false, 0, true, 4, 0, 2)), // Rs != 31
            DecodeOutcome::Undefined
        );
    }

    /// Holds one reservation for the core, and notes what is asked of it.
    #[derive(Default)]
    struct Holder {
        held: Option<u128>,
        calls: Vec<(&'static str, u128)>,
        /// Reservations that somebody else's store ends at once.
        losses: u32,
    }

    impl BlockOwner for Holder {
        fn enter(&mut self, _ctx: &CpuContext) -> bool {
            false
        }
        fn mark_exclusive(&mut self, addr: GuestVAddr) {
            self.calls.push(("mark", addr.get().into()));
        }
        fn keep_exclusive(&mut self, value: u128) {
            self.calls.push(("keep", value));
            self.held = match self.losses.checked_sub(1) {
                Some(left) => {
                    self.losses = left;
                    None
                }
                None => Some(value),
            };
        }
        fn store_exclusive(&mut self, addr: GuestVAddr, mut store: impl FnMut(u128) -> bool) {
            self.calls.push(("store", addr.get().into()));
            if let Some(expected) = self.held.take() {
                store(expected);
            }
        }
        fn clear_exclusive(&mut self) {
            self.calls.push(("clear", 0));
            self.held = None;
        }
    }

    const SVC: u32 = 0xD400_0001;

    /// Runs `code` and an `SVC` for `owner`, with `x1` at the data. Returns the registers.
    fn run_for(
        owner: &mut Holder,
        env: &mut AtomicEnv,
        code: &[u32],
        x: &[(usize, u64)],
    ) -> CpuContext {
        for (at, &opcode) in (BASE_PC.get()..).step_by(4).zip(code.iter().chain(&[SVC])) {
            env.code.insert(GuestVAddr::new(at), opcode);
        }
        let mut ctx = CpuContext {
            pc: BASE_PC,
            ..CpuContext::default()
        };
        ctx.x[1] = DATA_BASE;
        for &(register, value) in x {
            ctx.x[register] = value;
        }
        let mut interp = InterpA64::new();
        interp.take_over(&ctx);
        assert_eq!(
            interp.run_blocks(env, owner),
            BlocksEnd::Halt(HaltReason::Svc { imm: 0 })
        );
        interp.registers().clone()
    }

    #[test]
    fn the_owner_holds_the_reservation() {
        let data = u128::from(DATA_BASE);
        // Every width, one register and two: load to x0 (and x3), store of x2 (and x5), status in w4.
        for (load, store, size) in [
            (0x085F_7C20, 0x0804_7C22, 1),
            (0x485F_7C20, 0x4804_7C22, 2),
            (0x885F_7C20, 0x8804_7C22, 4),
            (0xC85F_7C20, 0xC804_7C22, 8),
            (0x887F_0C20, 0x8824_1422, 8),
            (0xC87F_0C20, 0xC824_1422, 16),
        ] {
            let mut env = AtomicEnv::new();
            let before: [u8; 16] = std::array::from_fn(|i| u8::try_from(i).unwrap() + 0x81);
            env.put_bytes(DATA_BASE, &before);
            let mut value = [0; 16];
            value[..size].copy_from_slice(&before[..size]);
            let value = u128::from_le_bytes(value);

            let mut owner = Holder::default();
            run_for(&mut owner, &mut env, &[load], &[]);
            assert_eq!(
                owner.calls,
                [("mark", data), ("keep", value), ("clear", 0)],
                "{size} bytes: load, then the call to the kernel"
            );
            owner.held = Some(value);
            owner.calls.clear();
            // Another run, as when the translation did the load.
            let words = [
                (2, 0x1111_1111_1111_1111),
                (4, 7),
                (5, 0x2222_2222_2222_2222),
            ];
            let ctx = run_for(&mut owner, &mut env, &[store], &words);
            assert_eq!(owner.calls[0], ("store", data), "{size} bytes");
            assert_eq!(ctx.x[4], 0, "{size} bytes: the store goes through");
            let after: [u8; 16] = env.read_bytes(GuestVAddr::new(DATA_BASE)).unwrap();
            assert!(after[..size].iter().all(|b| matches!(b, 0x11 | 0x22)));
            assert_eq!(after[size..], before[size..], "{size} bytes");

            owner.held = None;
            owner.calls.clear();
            let ctx = run_for(&mut owner, &mut env, &[load, 0xD503_3F5F, store], &words);
            assert_eq!(ctx.x[4], 1, "{size} bytes: CLREX in between");
            let calls: Vec<&str> = owner.calls.iter().map(|call| call.0).collect();
            assert_eq!(calls, ["mark", "keep", "clear", "store", "clear"]);
            // The owner lost it, although this environment still has its own.
            env.phys_res = Some((GuestVAddr::new(DATA_BASE), u8::try_from(size).unwrap()));
            let ctx = run_for(&mut owner, &mut env, &[store], &words);
            assert_eq!(ctx.x[4], 1, "{size} bytes: no reservation");
        }
    }

    #[test]
    fn an_atomic_uses_the_reservation_of_the_owner() {
        let data = u128::from(DATA_BASE);
        for (name, code, expected) in [
            ("ldadd x2, x0, [x1]", 0xF822_0020, (15, 5)),
            ("swp x2, x0, [x1]", 0xF822_8020, (10, 5)),
            ("cas x3, x2, [x1]", 0xC8A3_7C22, (10, 0)),
            ("cas x4, x2, [x1], another value", 0xC8A4_7C22, (5, 0)),
            ("casp x6, x7, x2, x3, [x1]", 0x4826_7C22, (5, 0)),
            ("casp w8, w9, w2, w3, [x1]", 0x0828_7C22, (0x5_0000_000A, 0)),
        ] {
            let mut env = AtomicEnv::new();
            env.put_bytes(DATA_BASE, &5_u128.to_le_bytes());
            let mut owner = Holder {
                losses: 1,
                ..Holder::default()
            };
            let x = [(2, 10), (3, 5), (4, 6), (6, 5), (7, 1), (8, 5)];
            let ctx = run_for(&mut owner, &mut env, &[code], &x);
            let after = u64::from_le_bytes(env.read_bytes(GuestVAddr::new(DATA_BASE)).unwrap());
            assert_eq!((after, ctx.x[0]), expected, "{name}");
            let attempt = [("mark", data), ("keep", 5), ("store", data)];
            // The first attempt loses it. The last two are of the instruction and of the SVC.
            let calls = [&attempt[..], &attempt, &[("clear", 0), ("clear", 0)]].concat();
            assert_eq!(owner.calls, calls, "{name}");
            assert_eq!(env.write_excl_calls, 1, "{name}");
        }
    }

    #[test]
    fn a_load_that_faults_leaves_no_reservation() {
        let mut env = AtomicEnv::new();
        env.fault_read_addr = Some(DATA_BASE);
        env.code.insert(BASE_PC, 0xC85F_7C20);
        let mut core = InterpA64::with_context(CpuContext {
            pc: BASE_PC,
            ..CpuContext::default()
        });
        core.ctx_mut().x[1] = DATA_BASE;
        let mut owner = Holder::default();
        assert!(matches!(
            core.run_blocks(&mut env, &mut owner),
            BlocksEnd::Halt(HaltReason::MemoryFault { pc: BASE_PC, .. })
        ));
        assert_eq!(owner.calls, [("mark", u128::from(DATA_BASE)), ("clear", 0)]);
    }

    #[test]
    fn an_atomic_that_has_to_try_again_looks_at_the_interrupts_of_the_owner() {
        let owners = viberden_types::cpu::CpuInterruptController::new(None);
        let mut core = InterpA64::with_context(CpuContext {
            pc: BASE_PC,
            ..CpuContext::default()
        })
        .interrupted_by(owners.handle());
        core.ctx_mut().x[1] = DATA_BASE;
        let mut env = AtomicEnv::new();
        env.code.insert(BASE_PC, 0xF822_0020); // ldadd x2, x0, [x1]
        env.fail_writes_left = 3;
        env.interrupt_on_retry = Some((owners.handle(), InterruptMask::BREAK_LOOP));
        assert_eq!(
            core.run_blocks(&mut env, &mut Holder::default()),
            BlocksEnd::Halt(HaltReason::Interrupt(
                ActiveInterrupts::new(InterruptMask::BREAK_LOOP).unwrap()
            ))
        );
        assert_eq!(env.write_excl_calls, 3);
        assert_eq!(core.registers().pc, BASE_PC);
    }
}
