//! Thumb-16 and Thumb-2 (`CPSR.T == 1`) instruction decoder and executor for [`InterpA32`].

use viberden_types::addr::GuestVAddr;
use viberden_types::cpu::{CpuEnv, HaltReason};

use super::{
    Cp15PairOp, Cp15WordOp, ExclusiveReservationA32, InterpA32, add_with_carry_32, arm_shift_c,
    cond_passes, mem_fault, sign_extend_32, trunc_u8, trunc_u16, trunc_u32,
};

fn thumb_unsupported(pc: u32, opcode: u32) -> HaltReason {
    HaltReason::UnsupportedInstruction {
        pc: GuestVAddr::new(u64::from(pc)),
        opcode,
    }
}

pub(super) const fn is_thumb32(hw1: u16) -> bool {
    hw1 >= 0xE800
}

pub(super) fn exec_thumb<E: CpuEnv>(
    core: &mut InterpA32<E>,
    env: &mut E,
    pc: u32,
) -> Option<HaltReason> {
    let hw1 = match InterpA32::read_code_u16(env, pc) {
        Ok(half) => half,
        Err(fault) => return Some(mem_fault(pc, fault)),
    };
    if is_thumb32(hw1) {
        let hw2 = match InterpA32::read_code_u16(env, pc.wrapping_add(2)) {
            Ok(half) => half,
            Err(fault) => return Some(mem_fault(pc, fault)),
        };
        return exec_thumb32(core, env, pc, hw1, hw2);
    }
    exec_thumb16(core, env, pc, hw1)
}

fn exec_thumb16<E: CpuEnv>(
    core: &mut InterpA32<E>,
    env: &mut E,
    pc: u32,
    hw: u16,
) -> Option<HaltReason> {
    let op = u32::from(hw);
    match hw >> 11 {
        0..=3 => exec_t16_shift_add_sub_mov(core, pc, op),
        4..=7 => exec_t16_mov_cmp_add_sub_imm8(core, pc, op),
        8 => exec_t16_dp_or_special(core, pc, op),
        10..=11 => exec_t16_ldst_reg(core, env, pc, op),
        12..=17 => exec_t16_ldst_imm(core, env, pc, op),
        18..=19 => exec_t16_ldst_sp(core, env, pc, op),
        22..=23 => exec_t16_misc(core, env, pc, op),
        26..=27 => exec_t16_cond_branch_or_svc(core, env, pc, op),
        28 => {
            let imm11 = op & 0x7FF;
            let offset = sign_extend_32(imm11 << 1, 12).cast_unsigned();
            core.set_reg(15, pc.wrapping_add(4).wrapping_add(offset));
            None
        }
        _ => Some(thumb_unsupported(pc, op)),
    }
}

fn exec_t16_shift_add_sub_mov<E: CpuEnv>(
    core: &mut InterpA32<E>,
    pc: u32,
    op: u32,
) -> Option<HaltReason> {
    let rd = (op & 0x7) as usize;
    let rm = ((op >> 3) & 0x7) as usize;
    let sub = (op >> 11) & 0x3;
    if sub < 3 {
        let imm5 = (op >> 6) & 0x1F;
        let (res, carry) = arm_shift_c(core.reg(rm), sub, imm5, core.ctx.cpsr.c());
        core.set_reg(rd, res);
        core.ctx
            .cpsr
            .set_nzcv((res >> 31) != 0, res == 0, carry, core.ctx.cpsr.v());
    } else {
        let is_imm = (op & (1 << 10)) != 0;
        let is_sub = (op & (1 << 9)) != 0;
        let rn_or_imm = (op >> 6) & 0x7;
        let rhs = if is_imm {
            rn_or_imm
        } else {
            core.reg(rn_or_imm as usize)
        };
        let lhs = core.reg(rm);
        let (res, carry, ovf) = if is_sub {
            add_with_carry_32(lhs, !rhs, true)
        } else {
            add_with_carry_32(lhs, rhs, false)
        };
        core.set_reg(rd, res);
        core.ctx
            .cpsr
            .set_nzcv((res >> 31) != 0, res == 0, carry, ovf);
    }
    core.set_reg(15, pc.wrapping_add(2));
    None
}

fn exec_t16_mov_cmp_add_sub_imm8<E: CpuEnv>(
    core: &mut InterpA32<E>,
    pc: u32,
    op: u32,
) -> Option<HaltReason> {
    let kind = (op >> 11) & 0x3;
    let rd = ((op >> 8) & 0x7) as usize;
    let imm8 = op & 0xFF;
    match kind {
        0 => {
            core.set_reg(rd, imm8);
            core.ctx
                .cpsr
                .set_nzcv(false, imm8 == 0, core.ctx.cpsr.c(), core.ctx.cpsr.v());
        }
        1 => {
            let (res, carry, ovf) = add_with_carry_32(core.reg(rd), !imm8, true);
            core.ctx
                .cpsr
                .set_nzcv((res >> 31) != 0, res == 0, carry, ovf);
        }
        2 => {
            let (res, carry, ovf) = add_with_carry_32(core.reg(rd), imm8, false);
            core.set_reg(rd, res);
            core.ctx
                .cpsr
                .set_nzcv((res >> 31) != 0, res == 0, carry, ovf);
        }
        _ => {
            let (res, carry, ovf) = add_with_carry_32(core.reg(rd), !imm8, true);
            core.set_reg(rd, res);
            core.ctx
                .cpsr
                .set_nzcv((res >> 31) != 0, res == 0, carry, ovf);
        }
    }
    core.set_reg(15, pc.wrapping_add(2));
    None
}

fn exec_t16_dp_or_special<E: CpuEnv>(
    core: &mut InterpA32<E>,
    pc: u32,
    op: u32,
) -> Option<HaltReason> {
    if (op & 0x0400) == 0 {
        let dp_op = (op >> 6) & 0xF;
        let rm = ((op >> 3) & 0x7) as usize;
        let rdn = (op & 0x7) as usize;
        let lhs = core.reg(rdn);
        let rhs = core.reg(rm);
        let old_c = core.ctx.cpsr.c();
        let old_v = core.ctx.cpsr.v();
        let (res, write_rd, new_c, new_v) = match dp_op {
            0 => (lhs & rhs, true, old_c, old_v),
            1 => (lhs ^ rhs, true, old_c, old_v),
            5 => {
                let (val, carry, ovf) = add_with_carry_32(lhs, rhs, old_c);
                (val, true, carry, ovf)
            }
            6 => {
                let (val, carry, ovf) = add_with_carry_32(lhs, !rhs, old_c);
                (val, true, carry, ovf)
            }
            8 => (lhs & rhs, false, old_c, old_v),
            9 => {
                let (val, carry, ovf) = add_with_carry_32(!rhs, 0, true);
                (val, true, carry, ovf)
            }
            10 => {
                let (val, carry, ovf) = add_with_carry_32(lhs, !rhs, true);
                (val, false, carry, ovf)
            }
            11 => {
                let (val, carry, ovf) = add_with_carry_32(lhs, rhs, false);
                (val, false, carry, ovf)
            }
            12 => (lhs | rhs, true, old_c, old_v),
            13 => (lhs.wrapping_mul(rhs), true, old_c, old_v),
            14 => (lhs & !rhs, true, old_c, old_v),
            15 => (!rhs, true, old_c, old_v),
            _ => return Some(thumb_unsupported(pc, op)),
        };
        if write_rd {
            core.set_reg(rdn, res);
        }
        core.ctx
            .cpsr
            .set_nzcv((res >> 31) != 0, res == 0, new_c, new_v);
        core.set_reg(15, pc.wrapping_add(2));
        return None;
    }

    let sub = (op >> 8) & 0x3;
    let rm = ((op >> 3) & 0xF) as usize;
    let rdn = (((op >> 4) & 0x8).wrapping_add(op & 0x7)) as usize;
    let rm_val = if rm == 15 {
        pc.wrapping_add(4)
    } else {
        core.reg(rm)
    };
    match sub {
        0 => {
            let lhs = if rdn == 15 {
                pc.wrapping_add(4)
            } else {
                core.reg(rdn)
            };
            let res = lhs.wrapping_add(rm_val);
            if rdn == 15 {
                core.set_reg(15, res & !1);
                return None;
            }
            core.set_reg(rdn, res);
        }
        1 => {
            let lhs = core.reg(rdn);
            let (res, carry, ovf) = add_with_carry_32(lhs, !rm_val, true);
            core.ctx
                .cpsr
                .set_nzcv((res >> 31) != 0, res == 0, carry, ovf);
        }
        2 => {
            if rdn == 15 {
                core.set_reg(15, rm_val & !1);
                return None;
            }
            core.set_reg(rdn, rm_val);
        }
        _ => {
            let link = (op & (1 << 7)) != 0;
            if link {
                core.set_reg(14, pc.wrapping_add(3));
            }
            core.write_pc_interwork(rm_val);
            return None;
        }
    }
    core.set_reg(15, pc.wrapping_add(2));
    None
}

fn exec_t16_ldst_reg<E: CpuEnv>(
    core: &mut InterpA32<E>,
    env: &mut E,
    pc: u32,
    op: u32,
) -> Option<HaltReason> {
    let sub = (op >> 9) & 0x7;
    let rm = ((op >> 6) & 0x7) as usize;
    let rn = ((op >> 3) & 0x7) as usize;
    let rt = (op & 0x7) as usize;
    let addr = core.reg(rn).wrapping_add(core.reg(rm));
    let va = GuestVAddr::new(u64::from(addr));
    let res = match sub {
        0 => env.write_u32(va, core.reg(rt)),
        1 => env.write_u16(va, trunc_u16(core.reg(rt))),
        2 => env.write_u8(va, trunc_u8(core.reg(rt))),
        3 => env
            .read_u8(va)
            .map(|v| core.set_reg(rt, i32::from(v.cast_signed()).cast_unsigned())),
        4 => env.read_u32(va).map(|v| core.set_reg(rt, v)),
        5 => env.read_u16(va).map(|v| core.set_reg(rt, u32::from(v))),
        6 => env.read_u8(va).map(|v| core.set_reg(rt, u32::from(v))),
        _ => env
            .read_u16(va)
            .map(|v| core.set_reg(rt, i32::from(v.cast_signed()).cast_unsigned())),
    };
    if let Err(fault) = res {
        return Some(mem_fault(pc, fault));
    }
    core.set_reg(15, pc.wrapping_add(2));
    None
}

fn exec_t16_ldst_imm<E: CpuEnv>(
    core: &mut InterpA32<E>,
    env: &mut E,
    pc: u32,
    op: u32,
) -> Option<HaltReason> {
    let top = (op >> 11) & 0x1F;
    let imm5 = (op >> 6) & 0x1F;
    let rn = ((op >> 3) & 0x7) as usize;
    let rt = (op & 0x7) as usize;
    let base = core.reg(rn);
    let res = match top {
        12 => env.write_u32(
            GuestVAddr::new(u64::from(base.wrapping_add(imm5 << 2))),
            core.reg(rt),
        ),
        13 => env
            .read_u32(GuestVAddr::new(u64::from(base.wrapping_add(imm5 << 2))))
            .map(|v| core.set_reg(rt, v)),
        14 => env.write_u8(
            GuestVAddr::new(u64::from(base.wrapping_add(imm5))),
            trunc_u8(core.reg(rt)),
        ),
        15 => env
            .read_u8(GuestVAddr::new(u64::from(base.wrapping_add(imm5))))
            .map(|v| core.set_reg(rt, u32::from(v))),
        16 => env.write_u16(
            GuestVAddr::new(u64::from(base.wrapping_add(imm5 << 1))),
            trunc_u16(core.reg(rt)),
        ),
        _ => env
            .read_u16(GuestVAddr::new(u64::from(base.wrapping_add(imm5 << 1))))
            .map(|v| core.set_reg(rt, u32::from(v))),
    };
    if let Err(fault) = res {
        return Some(mem_fault(pc, fault));
    }
    core.set_reg(15, pc.wrapping_add(2));
    None
}

fn exec_t16_ldst_sp<E: CpuEnv>(
    core: &mut InterpA32<E>,
    env: &mut E,
    pc: u32,
    op: u32,
) -> Option<HaltReason> {
    let load = (op & (1 << 11)) != 0;
    let rt = ((op >> 8) & 0x7) as usize;
    let imm8 = (op & 0xFF) << 2;
    let va = GuestVAddr::new(u64::from(core.reg(13).wrapping_add(imm8)));
    let res = if load {
        env.read_u32(va).map(|v| core.set_reg(rt, v))
    } else {
        env.write_u32(va, core.reg(rt))
    };
    if let Err(fault) = res {
        return Some(mem_fault(pc, fault));
    }
    core.set_reg(15, pc.wrapping_add(2));
    None
}

fn exec_t16_misc<E: CpuEnv>(
    core: &mut InterpA32<E>,
    env: &mut E,
    pc: u32,
    op: u32,
) -> Option<HaltReason> {
    if op == 0xBF00 {
        core.set_reg(15, pc.wrapping_add(2));
        return None;
    }
    if (op & 0xFF00) == 0xBE00 {
        return Some(HaltReason::Breakpoint {
            pc: GuestVAddr::new(u64::from(pc)),
            imm: trunc_u16(op & 0xFF),
        });
    }
    if (op & 0xFE00) == 0xB400 {
        let mut mask = op & 0xFF;
        if (op & (1 << 8)) != 0 {
            mask |= 1 << 14;
        }
        let total = mask.count_ones().wrapping_mul(4);
        let new_sp = core.reg(13).wrapping_sub(total);
        let mut addr = new_sp;
        for reg_idx in 0..16_usize {
            if (mask & (1 << reg_idx)) != 0 {
                if let Err(fault) =
                    env.write_u32(GuestVAddr::new(u64::from(addr)), core.reg(reg_idx))
                {
                    return Some(mem_fault(pc, fault));
                }
                addr = addr.wrapping_add(4);
            }
        }
        core.set_reg(13, new_sp);
        core.set_reg(15, pc.wrapping_add(2));
        return None;
    }
    if (op & 0xFE00) == 0xBC00 {
        let mask = op & 0xFF;
        let pop_pc = (op & (1 << 8)) != 0;
        let mut addr = core.reg(13);
        for reg_idx in 0..8_usize {
            if (mask & (1 << reg_idx)) != 0 {
                match env.read_u32(GuestVAddr::new(u64::from(addr))) {
                    Ok(val) => core.set_reg(reg_idx, val),
                    Err(fault) => return Some(mem_fault(pc, fault)),
                }
                addr = addr.wrapping_add(4);
            }
        }
        let mut loaded_pc = None;
        if pop_pc {
            match env.read_u32(GuestVAddr::new(u64::from(addr))) {
                Ok(val) => loaded_pc = Some(val),
                Err(fault) => return Some(mem_fault(pc, fault)),
            }
            addr = addr.wrapping_add(4);
        }
        core.set_reg(13, addr);
        if let Some(target) = loaded_pc {
            core.write_pc_interwork(target);
            return None;
        }
        core.set_reg(15, pc.wrapping_add(2));
        return None;
    }
    Some(thumb_unsupported(pc, op))
}

fn exec_t16_cond_branch_or_svc<E: CpuEnv>(
    core: &mut InterpA32<E>,
    env: &mut E,
    pc: u32,
    op: u32,
) -> Option<HaltReason> {
    let cond = (op >> 8) & 0xF;
    if cond == 0xF {
        core.exclusive = None;
        env.clear_exclusive();
        core.set_reg(15, pc.wrapping_add(2));
        env.add_ticks(1);
        return Some(HaltReason::Svc {
            imm: trunc_u16(op & 0xFF),
        });
    }
    if cond == 0xE {
        return Some(HaltReason::UndefinedInstruction {
            pc: GuestVAddr::new(u64::from(pc)),
            opcode: op,
        });
    }
    if cond_passes(cond, core.ctx.cpsr) {
        let offset = sign_extend_32((op & 0xFF) << 1, 9).cast_unsigned();
        core.set_reg(15, pc.wrapping_add(4).wrapping_add(offset));
    } else {
        core.set_reg(15, pc.wrapping_add(2));
    }
    None
}

fn exec_thumb32<E: CpuEnv>(
    core: &mut InterpA32<E>,
    env: &mut E,
    pc: u32,
    hw1: u16,
    hw2: u16,
) -> Option<HaltReason> {
    let full = (u32::from(hw1) << 16).wrapping_add(u32::from(hw2));

    if full == 0xF3BF_8F2F {
        core.exclusive = None;
        env.clear_exclusive();
        core.set_reg(15, pc.wrapping_add(4));
        return None;
    }
    if (full & 0xFFFF_FFC0) == 0xF3BF_8F40 {
        let kind = (full >> 4) & 0x3;
        if kind == 2 {
            env.instruction_barrier();
            core.set_reg(15, pc.wrapping_add(4));
            return None;
        }
        if kind == 0 || kind == 1 {
            core.set_reg(15, pc.wrapping_add(4));
            return None;
        }
    }
    // Thumb-2 UDF.W: 1111 0111 1111 imm4 | 1010 imm12
    if (hw1 & 0xFFF0) == 0xF7F0 && (hw2 & 0xF000) == 0xA000 {
        return Some(HaltReason::UndefinedInstruction {
            pc: GuestVAddr::new(u64::from(pc)),
            opcode: full,
        });
    }
    // Thumb-2 BL (hw2 & 0xD000 == 0xD000) / BLX imm (hw2 & 0xD000 == 0xC000)
    if (hw1 & 0xF800) == 0xF000 && (hw2 & 0xC000) == 0xC000 {
        let is_bl = (hw2 & 0x1000) != 0;
        if !is_bl && (hw2 & 1) != 0 {
            return Some(thumb_unsupported(pc, full));
        }
        let sign_bit = u32::from((hw1 >> 10) & 1);
        let j1 = u32::from((hw2 >> 13) & 1);
        let j2 = u32::from((hw2 >> 11) & 1);
        let i1 = (!(j1 ^ sign_bit)) & 1;
        let i2 = (!(j2 ^ sign_bit)) & 1;
        let imm10 = u32::from(hw1 & 0x3FF);
        let imm11 = u32::from(hw2 & 0x7FF);
        let raw = (sign_bit << 24)
            .wrapping_add(i1 << 23)
            .wrapping_add(i2 << 22)
            .wrapping_add(imm10 << 12)
            .wrapping_add(imm11 << 1);
        let offset = sign_extend_32(raw, 25).cast_unsigned();
        core.set_reg(14, pc.wrapping_add(5));
        if is_bl {
            core.set_reg(15, pc.wrapping_add(4).wrapping_add(offset));
        } else {
            core.ctx.cpsr.set_t(false);
            core.set_reg(15, (pc.wrapping_add(4) & !3).wrapping_add(offset & !3));
        }
        return None;
    }
    if (hw1 & 0xFB70) == 0xF240 && (hw2 & 0x8000) == 0 {
        let is_top = (hw1 & 0x0080) != 0;
        let i_bit = u32::from((hw1 >> 10) & 1);
        let imm4 = u32::from(hw1 & 0xF);
        let imm3 = u32::from((hw2 >> 12) & 0x7);
        let rd = ((hw2 >> 8) & 0xF) as usize;
        let imm8 = u32::from(hw2 & 0xFF);
        let imm16 = (imm4 << 12)
            .wrapping_add(i_bit << 11)
            .wrapping_add(imm3 << 8)
            .wrapping_add(imm8);
        if is_top {
            let merged = (core.reg(rd) & 0x0000_FFFF).wrapping_add(imm16 << 16);
            core.set_reg(rd, merged);
        } else {
            core.set_reg(rd, imm16);
        }
        core.set_reg(15, pc.wrapping_add(4));
        return None;
    }
    if (hw1 & 0xFFE0) == 0xE840 {
        let load = (hw1 & 0x0010) != 0;
        let rn = (hw1 & 0xF) as usize;
        let rt = ((hw2 >> 12) & 0xF) as usize;
        let rd = ((hw2 >> 8) & 0xF) as usize;
        let imm8 = u32::from(hw2 & 0xFF) << 2;
        let addr = core.reg(rn).wrapping_add(imm8);
        let va = GuestVAddr::new(u64::from(addr));
        if load {
            let val = match env.read_exclusive_u32(va) {
                Ok(v) => v,
                Err(fault) => return Some(mem_fault(pc, fault)),
            };
            core.exclusive = Some(ExclusiveReservationA32 {
                addr,
                width: 4,
                expected: u64::from(val),
            });
            core.set_reg(rt, val);
        } else {
            let res = core.exclusive.take();
            let ok = match res {
                Some(r) if r.addr == addr && r.width == 4 => {
                    match env.write_exclusive_u32(va, core.reg(rt), trunc_u32(r.expected)) {
                        Ok(ok) => ok,
                        Err(fault) => return Some(mem_fault(pc, fault)),
                    }
                }
                _ => false,
            };
            core.set_reg(rd, u32::from(!ok));
        }
        core.set_reg(15, pc.wrapping_add(4));
        return None;
    }
    if (hw1 & 0xFF00) == 0xEE00 && (hw2 & 0x0F10) == 0x0F10 {
        let is_mrc = (hw1 & 0x0010) != 0;
        let op = Cp15WordOp {
            pc,
            opcode: full,
            opc1: u32::from((hw1 >> 5) & 0x7),
            rt: ((hw2 >> 12) & 0xF) as usize,
            crn: u32::from(hw1 & 0xF),
            crm: u32::from(hw2 & 0xF),
            opc2: u32::from((hw2 >> 5) & 0x7),
        };
        let res = if is_mrc {
            core.exec_cp15_mrc(op)
        } else {
            core.exec_cp15_mcr(env, op)
        };
        if let Err(halt) = res {
            return Some(halt);
        }
        core.set_reg(15, pc.wrapping_add(4));
        return None;
    }
    if (hw1 & 0xFFF0) == 0xEC50 && (hw2 & 0x0F00) == 0x0F00 {
        let op = Cp15PairOp {
            pc,
            opcode: full,
            opc: u32::from((hw2 >> 4) & 0xF),
            rt: ((hw2 >> 12) & 0xF) as usize,
            rt2: (hw1 & 0xF) as usize,
            crm: u32::from(hw2 & 0xF),
        };
        if let Err(halt) = core.exec_cp15_mrrc(env, op) {
            return Some(halt);
        }
        core.set_reg(15, pc.wrapping_add(4));
        return None;
    }

    Some(thumb_unsupported(pc, full))
}
