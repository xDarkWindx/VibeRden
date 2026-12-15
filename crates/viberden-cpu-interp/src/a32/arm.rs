//! ARM (A32, `CPSR.T == 0`) instruction decoder and executor for [`InterpA32`].

use viberden_types::addr::GuestVAddr;
use viberden_types::cpu::{CpuEnv, HaltReason};

use super::{
    Cp15PairOp, Cp15WordOp, ExclusiveReservationA32, InterpA32, add_with_carry_32,
    arm_expand_imm_c, arm_shift_c, cond_passes, mem_fault, sign_extend_32, trunc_u8, trunc_u16,
    trunc_u32,
};

fn arm_read_reg<E: CpuEnv>(core: &InterpA32<E>, reg: usize, pc: u32) -> u32 {
    if reg == 15 {
        pc.wrapping_add(8)
    } else {
        core.reg(reg)
    }
}

fn arm_unsupported(pc: u32, opcode: u32) -> HaltReason {
    HaltReason::UnsupportedInstruction {
        pc: GuestVAddr::new(u64::from(pc)),
        opcode,
    }
}

pub(super) fn exec_arm<E: CpuEnv>(
    core: &mut InterpA32<E>,
    env: &mut E,
    pc: u32,
) -> Option<HaltReason> {
    let opcode = match InterpA32::read_code_u32(env, pc) {
        Ok(op) => op,
        Err(fault) => return Some(mem_fault(pc, fault)),
    };

    let cond = opcode >> 28;
    if cond == 0xF {
        return exec_arm_uncond(core, env, pc, opcode);
    }

    if !cond_passes(cond, core.ctx.cpsr) {
        core.set_reg(15, pc.wrapping_add(4));
        return None;
    }

    let op_group = (opcode >> 25) & 0x7;
    match op_group {
        0 => exec_arm_group0(core, env, pc, opcode),
        1 => exec_arm_group1(core, pc, opcode),
        2 => exec_arm_ldst_imm(core, env, pc, opcode),
        3 => exec_arm_group3(core, env, pc, opcode),
        4 => exec_arm_ldm_stm(core, env, pc, opcode),
        5 => exec_arm_branch(core, pc, opcode),
        6 => exec_arm_coproc_6(core, env, pc, opcode),
        _ => exec_arm_group7(core, env, pc, opcode),
    }
}

fn exec_arm_uncond<E: CpuEnv>(
    core: &mut InterpA32<E>,
    env: &mut E,
    pc: u32,
    opcode: u32,
) -> Option<HaltReason> {
    if opcode == 0xF57F_F01F {
        core.exclusive = None;
        env.clear_exclusive();
        core.set_reg(15, pc.wrapping_add(4));
        return None;
    }
    if (opcode & 0xFFFF_FFC0) == 0xF57F_F040 {
        let kind = (opcode >> 4) & 0x3;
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
    if (opcode & 0xFE00_0000) == 0xFA00_0000 {
        let half_bit = (opcode >> 23) & 2;
        let imm24 = opcode & 0x00FF_FFFF;
        let offset = sign_extend_32((imm24 << 2).wrapping_add(half_bit), 26).cast_unsigned();
        core.set_reg(14, pc.wrapping_add(4));
        core.ctx.cpsr.set_t(true);
        core.set_reg(15, pc.wrapping_add(8).wrapping_add(offset) & !1);
        return None;
    }
    Some(arm_unsupported(pc, opcode))
}

fn exec_arm_group0<E: CpuEnv>(
    core: &mut InterpA32<E>,
    env: &mut E,
    pc: u32,
    opcode: u32,
) -> Option<HaltReason> {
    if (opcode & 0x0FF0_00F0) == 0x0120_0070 {
        if (opcode >> 28) != 0xE {
            return Some(arm_unsupported(pc, opcode));
        }
        let imm16 = trunc_u16(((opcode >> 4) & 0xFFF0).wrapping_add(opcode & 0xF));
        return Some(HaltReason::Breakpoint {
            pc: GuestVAddr::new(u64::from(pc)),
            imm: imm16,
        });
    }
    if (opcode & 0x0FFF_FFD0) == 0x012F_FF10 {
        let rm = (opcode & 0xF) as usize;
        let link = (opcode & 0x20) != 0;
        let target = arm_read_reg(core, rm, pc);
        if link {
            core.set_reg(14, pc.wrapping_add(4));
        }
        core.write_pc_interwork(target);
        return None;
    }
    if (opcode & 0x0F80_0FF0) == 0x0180_0F90 {
        return exec_arm_exclusive(core, env, pc, opcode);
    }
    if (opcode & 0x0FC0_00F0) == 0x0000_0090 {
        let accumulate = (opcode & (1 << 21)) != 0;
        let set_flags = (opcode & (1 << 20)) != 0;
        let rd = ((opcode >> 16) & 0xF) as usize;
        let ra = ((opcode >> 12) & 0xF) as usize;
        let rm = ((opcode >> 8) & 0xF) as usize;
        let rn = (opcode & 0xF) as usize;
        let mut res = core.reg(rn).wrapping_mul(core.reg(rm));
        if accumulate {
            res = res.wrapping_add(core.reg(ra));
        }
        core.set_reg(rd, res);
        if set_flags {
            core.ctx.cpsr.set_nzcv(
                (res >> 31) != 0,
                res == 0,
                core.ctx.cpsr.c(),
                core.ctx.cpsr.v(),
            );
        }
        core.set_reg(15, pc.wrapping_add(4));
        return None;
    }
    if (opcode & 0x0E00_0090) == 0x0000_0090 {
        return exec_arm_ldst_extra(core, env, pc, opcode);
    }
    if (opcode & (1 << 4)) == 0 {
        let rm = (opcode & 0xF) as usize;
        let stype = (opcode >> 5) & 0x3;
        let imm5 = (opcode >> 7) & 0x1F;
        let rm_val = arm_read_reg(core, rm, pc);
        let (rhs, shifter_c) = arm_shift_c(rm_val, stype, imm5, core.ctx.cpsr.c());
        return exec_arm_dp(core, pc, opcode, rhs, shifter_c);
    }
    Some(arm_unsupported(pc, opcode))
}

fn exec_arm_group1<E: CpuEnv>(core: &mut InterpA32<E>, pc: u32, opcode: u32) -> Option<HaltReason> {
    if (opcode & 0x0FFF_FFF0) == 0x0320_F000 {
        core.set_reg(15, pc.wrapping_add(4));
        return None;
    }
    if (opcode & 0x0FB0_0000) == 0x0300_0000 {
        let is_top = (opcode & (1 << 22)) != 0;
        let rd = ((opcode >> 12) & 0xF) as usize;
        let imm16 = ((opcode >> 4) & 0xF000).wrapping_add(opcode & 0xFFF);
        if is_top {
            let merged = (core.reg(rd) & 0x0000_FFFF).wrapping_add(imm16 << 16);
            core.set_reg(rd, merged);
        } else {
            core.set_reg(rd, imm16);
        }
        core.set_reg(15, pc.wrapping_add(4));
        return None;
    }
    let (rhs, shifter_c) = arm_expand_imm_c(opcode & 0xFFF, core.ctx.cpsr.c());
    exec_arm_dp(core, pc, opcode, rhs, shifter_c)
}

fn exec_arm_dp<E: CpuEnv>(
    core: &mut InterpA32<E>,
    pc: u32,
    opcode: u32,
    rhs: u32,
    shifter_c: bool,
) -> Option<HaltReason> {
    let op = (opcode >> 21) & 0xF;
    let set_flags = (opcode & (1 << 20)) != 0;
    let rn = ((opcode >> 16) & 0xF) as usize;
    let rd = ((opcode >> 12) & 0xF) as usize;
    if !set_flags && (8..=11).contains(&op) {
        return Some(arm_unsupported(pc, opcode));
    }
    let lhs = arm_read_reg(core, rn, pc);
    let old_c = core.ctx.cpsr.c();
    let old_v = core.ctx.cpsr.v();
    let (result, write_rd, new_c, new_v) = match op {
        0 => (lhs & rhs, true, shifter_c, old_v),
        1 => (lhs ^ rhs, true, shifter_c, old_v),
        2 => {
            let (res, carry, ovf) = add_with_carry_32(lhs, !rhs, true);
            (res, true, carry, ovf)
        }
        3 => {
            let (res, carry, ovf) = add_with_carry_32(!lhs, rhs, true);
            (res, true, carry, ovf)
        }
        4 => {
            let (res, carry, ovf) = add_with_carry_32(lhs, rhs, false);
            (res, true, carry, ovf)
        }
        5 => {
            let (res, carry, ovf) = add_with_carry_32(lhs, rhs, old_c);
            (res, true, carry, ovf)
        }
        6 => {
            let (res, carry, ovf) = add_with_carry_32(lhs, !rhs, old_c);
            (res, true, carry, ovf)
        }
        7 => {
            let (res, carry, ovf) = add_with_carry_32(!lhs, rhs, old_c);
            (res, true, carry, ovf)
        }
        8 => (lhs & rhs, false, shifter_c, old_v),
        9 => (lhs ^ rhs, false, shifter_c, old_v),
        10 => {
            let (res, carry, ovf) = add_with_carry_32(lhs, !rhs, true);
            (res, false, carry, ovf)
        }
        11 => {
            let (res, carry, ovf) = add_with_carry_32(lhs, rhs, false);
            (res, false, carry, ovf)
        }
        12 => (lhs | rhs, true, shifter_c, old_v),
        13 => (rhs, true, shifter_c, old_v),
        14 => (lhs & !rhs, true, shifter_c, old_v),
        _ => (!rhs, true, shifter_c, old_v),
    };

    if write_rd && rd == 15 {
        if set_flags {
            return Some(arm_unsupported(pc, opcode));
        }
        core.write_pc_interwork(result);
        return None;
    }
    if set_flags {
        core.ctx
            .cpsr
            .set_nzcv((result >> 31) != 0, result == 0, new_c, new_v);
    }
    if write_rd {
        core.set_reg(rd, result);
    }
    core.set_reg(15, pc.wrapping_add(4));
    None
}

fn exec_arm_ldst_imm<E: CpuEnv>(
    core: &mut InterpA32<E>,
    env: &mut E,
    pc: u32,
    opcode: u32,
) -> Option<HaltReason> {
    let offset = opcode & 0xFFF;
    exec_arm_ldst_common(core, env, pc, opcode, offset)
}

fn exec_arm_group3<E: CpuEnv>(
    core: &mut InterpA32<E>,
    env: &mut E,
    pc: u32,
    opcode: u32,
) -> Option<HaltReason> {
    if (opcode & (1 << 4)) != 0 {
        if (opcode & 0x0FF0_00F0) == 0x07F0_00F0 {
            return Some(HaltReason::UndefinedInstruction {
                pc: GuestVAddr::new(u64::from(pc)),
                opcode,
            });
        }
        return Some(arm_unsupported(pc, opcode));
    }
    let rm = (opcode & 0xF) as usize;
    let stype = (opcode >> 5) & 0x3;
    let imm5 = (opcode >> 7) & 0x1F;
    let (offset, _) = arm_shift_c(core.reg(rm), stype, imm5, core.ctx.cpsr.c());
    exec_arm_ldst_common(core, env, pc, opcode, offset)
}

fn exec_arm_ldst_common<E: CpuEnv>(
    core: &mut InterpA32<E>,
    env: &mut E,
    pc: u32,
    opcode: u32,
    offset: u32,
) -> Option<HaltReason> {
    let pre_idx = (opcode & (1 << 24)) != 0;
    let add_off = (opcode & (1 << 23)) != 0;
    let byte_op = (opcode & (1 << 22)) != 0;
    let wback = (opcode & (1 << 21)) != 0;
    let load = (opcode & (1 << 20)) != 0;
    let rn = ((opcode >> 16) & 0xF) as usize;
    let rt = ((opcode >> 12) & 0xF) as usize;

    let base = arm_read_reg(core, rn, pc);
    let offset_addr = if add_off {
        base.wrapping_add(offset)
    } else {
        base.wrapping_sub(offset)
    };
    let addr = if pre_idx { offset_addr } else { base };
    let va = GuestVAddr::new(u64::from(addr));

    if load {
        let val = if byte_op {
            match env.read_u8(va) {
                Ok(byte_val) => u32::from(byte_val),
                Err(fault) => return Some(mem_fault(pc, fault)),
            }
        } else {
            match env.read_u32(va) {
                Ok(word_val) => word_val,
                Err(fault) => return Some(mem_fault(pc, fault)),
            }
        };
        if !pre_idx || wback {
            core.set_reg(rn, offset_addr);
        }
        if rt == 15 {
            core.write_pc_interwork(val);
            return None;
        }
        core.set_reg(rt, val);
    } else {
        let val = if rt == 15 {
            pc.wrapping_add(8)
        } else {
            core.reg(rt)
        };
        let res = if byte_op {
            env.write_u8(va, trunc_u8(val))
        } else {
            env.write_u32(va, val)
        };
        if let Err(fault) = res {
            return Some(mem_fault(pc, fault));
        }
        if !pre_idx || wback {
            core.set_reg(rn, offset_addr);
        }
    }
    core.set_reg(15, pc.wrapping_add(4));
    None
}

fn exec_arm_ldst_extra<E: CpuEnv>(
    core: &mut InterpA32<E>,
    env: &mut E,
    pc: u32,
    opcode: u32,
) -> Option<HaltReason> {
    let pre_idx = (opcode & (1 << 24)) != 0;
    let add_off = (opcode & (1 << 23)) != 0;
    let imm_flag = (opcode & (1 << 22)) != 0;
    let wback = (opcode & (1 << 21)) != 0;
    let load = (opcode & (1 << 20)) != 0;
    let rn = ((opcode >> 16) & 0xF) as usize;
    let rt = ((opcode >> 12) & 0xF) as usize;
    let op2 = (opcode >> 5) & 0x3;

    let offset = if imm_flag {
        ((opcode >> 4) & 0xF0).wrapping_add(opcode & 0xF)
    } else {
        core.reg((opcode & 0xF) as usize)
    };
    let base = arm_read_reg(core, rn, pc);
    let offset_addr = if add_off {
        base.wrapping_add(offset)
    } else {
        base.wrapping_sub(offset)
    };
    let addr = if pre_idx { offset_addr } else { base };
    let va = GuestVAddr::new(u64::from(addr));

    if load {
        let val = match op2 {
            1 => match env.read_u16(va) {
                Ok(half_val) => u32::from(half_val),
                Err(fault) => return Some(mem_fault(pc, fault)),
            },
            2 => match env.read_u8(va) {
                Ok(byte_val) => i32::from(byte_val.cast_signed()).cast_unsigned(),
                Err(fault) => return Some(mem_fault(pc, fault)),
            },
            3 => match env.read_u16(va) {
                Ok(half_val) => i32::from(half_val.cast_signed()).cast_unsigned(),
                Err(fault) => return Some(mem_fault(pc, fault)),
            },
            _ => return Some(arm_unsupported(pc, opcode)),
        };
        if !pre_idx || wback {
            core.set_reg(rn, offset_addr);
        }
        core.set_reg(rt, val);
    } else if op2 == 1 {
        if let Err(fault) = env.write_u16(va, trunc_u16(core.reg(rt))) {
            return Some(mem_fault(pc, fault));
        }
        if !pre_idx || wback {
            core.set_reg(rn, offset_addr);
        }
    } else {
        return Some(arm_unsupported(pc, opcode));
    }
    core.set_reg(15, pc.wrapping_add(4));
    None
}

fn exec_arm_ldm_stm<E: CpuEnv>(
    core: &mut InterpA32<E>,
    env: &mut E,
    pc: u32,
    opcode: u32,
) -> Option<HaltReason> {
    let pre_idx = (opcode & (1 << 24)) != 0;
    let add_off = (opcode & (1 << 23)) != 0;
    let load_psr = (opcode & (1 << 22)) != 0;
    let wback = (opcode & (1 << 21)) != 0;
    let load = (opcode & (1 << 20)) != 0;
    if load_psr {
        return Some(arm_unsupported(pc, opcode));
    }
    let rn = ((opcode >> 16) & 0xF) as usize;
    let reg_list = opcode & 0xFFFF;
    let total_bytes = reg_list.count_ones().wrapping_mul(4);
    let base = core.reg(rn);
    let mut addr = match (add_off, pre_idx) {
        (true, false) => base,
        (true, true) => base.wrapping_add(4),
        (false, false) => base.wrapping_sub(total_bytes).wrapping_add(4),
        (false, true) => base.wrapping_sub(total_bytes),
    };
    let final_base = if add_off {
        base.wrapping_add(total_bytes)
    } else {
        base.wrapping_sub(total_bytes)
    };

    let mut loaded_pc: Option<u32> = None;
    for reg_idx in 0..16_usize {
        if (reg_list & (1 << reg_idx)) == 0 {
            continue;
        }
        let va = GuestVAddr::new(u64::from(addr));
        if load {
            let val = match env.read_u32(va) {
                Ok(word_val) => word_val,
                Err(fault) => return Some(mem_fault(pc, fault)),
            };
            if reg_idx == 15 {
                loaded_pc = Some(val);
            } else {
                core.set_reg(reg_idx, val);
            }
        } else {
            let val = if reg_idx == 15 {
                pc.wrapping_add(8)
            } else {
                core.reg(reg_idx)
            };
            if let Err(fault) = env.write_u32(va, val) {
                return Some(mem_fault(pc, fault));
            }
        }
        addr = addr.wrapping_add(4);
    }
    if wback && (!load || (reg_list & (1 << rn)) == 0) {
        core.set_reg(rn, final_base);
    }
    if let Some(target) = loaded_pc {
        core.write_pc_interwork(target);
        return None;
    }
    core.set_reg(15, pc.wrapping_add(4));
    None
}

fn exec_arm_exclusive<E: CpuEnv>(
    core: &mut InterpA32<E>,
    env: &mut E,
    pc: u32,
    opcode: u32,
) -> Option<HaltReason> {
    let type_bits = (opcode >> 21) & 0x3;
    let load = (opcode & (1 << 20)) != 0;
    let rn = ((opcode >> 16) & 0xF) as usize;
    let rd = ((opcode >> 12) & 0xF) as usize;
    let rt = (opcode & 0xF) as usize;
    let addr = core.reg(rn);
    let va = GuestVAddr::new(u64::from(addr));

    if load {
        match type_bits {
            0 => {
                let val = match env.read_exclusive_u32(va) {
                    Ok(v) => v,
                    Err(fault) => return Some(mem_fault(pc, fault)),
                };
                core.exclusive = Some(ExclusiveReservationA32 {
                    addr,
                    width: 4,
                    expected: u64::from(val),
                });
                core.set_reg(rd, val);
            }
            2 => {
                let val = match env.read_exclusive_u8(va) {
                    Ok(v) => v,
                    Err(fault) => return Some(mem_fault(pc, fault)),
                };
                core.exclusive = Some(ExclusiveReservationA32 {
                    addr,
                    width: 1,
                    expected: u64::from(val),
                });
                core.set_reg(rd, u32::from(val));
            }
            3 => {
                let val = match env.read_exclusive_u16(va) {
                    Ok(v) => v,
                    Err(fault) => return Some(mem_fault(pc, fault)),
                };
                core.exclusive = Some(ExclusiveReservationA32 {
                    addr,
                    width: 2,
                    expected: u64::from(val),
                });
                core.set_reg(rd, u32::from(val));
            }
            _ => {
                let val = match env.read_exclusive_u64(va) {
                    Ok(v) => v,
                    Err(fault) => return Some(mem_fault(pc, fault)),
                };
                core.exclusive = Some(ExclusiveReservationA32 {
                    addr,
                    width: 8,
                    expected: val,
                });
                core.set_reg(rd, trunc_u32(val));
                core.set_reg(rd.saturating_add(1), trunc_u32(val >> 32));
            }
        }
    } else {
        let res = core.exclusive.take();
        let ok = match (type_bits, res) {
            (0, Some(r)) if r.addr == addr && r.width == 4 => {
                match env.write_exclusive_u32(va, core.reg(rt), trunc_u32(r.expected)) {
                    Ok(ok) => ok,
                    Err(fault) => return Some(mem_fault(pc, fault)),
                }
            }
            (2, Some(r)) if r.addr == addr && r.width == 1 => {
                match env.write_exclusive_u8(
                    va,
                    trunc_u8(core.reg(rt)),
                    trunc_u8(trunc_u32(r.expected)),
                ) {
                    Ok(ok) => ok,
                    Err(fault) => return Some(mem_fault(pc, fault)),
                }
            }
            (3, Some(r)) if r.addr == addr && r.width == 2 => {
                match env.write_exclusive_u16(
                    va,
                    trunc_u16(core.reg(rt)),
                    trunc_u16(trunc_u32(r.expected)),
                ) {
                    Ok(ok) => ok,
                    Err(fault) => return Some(mem_fault(pc, fault)),
                }
            }
            (1, Some(r)) if r.addr == addr && r.width == 8 => {
                let hi = core.reg(rt.saturating_add(1));
                let val = u64::from(core.reg(rt)).wrapping_add(u64::from(hi) << 32);
                match env.write_exclusive_u64(va, val, r.expected) {
                    Ok(ok) => ok,
                    Err(fault) => return Some(mem_fault(pc, fault)),
                }
            }
            _ => false,
        };
        core.set_reg(rd, u32::from(!ok));
    }
    core.set_reg(15, pc.wrapping_add(4));
    None
}

fn exec_arm_branch<E: CpuEnv>(core: &mut InterpA32<E>, pc: u32, opcode: u32) -> Option<HaltReason> {
    let link = (opcode & (1 << 24)) != 0;
    let imm24 = opcode & 0x00FF_FFFF;
    let offset = sign_extend_32(imm24 << 2, 26).cast_unsigned();
    if link {
        core.set_reg(14, pc.wrapping_add(4));
    }
    core.set_reg(15, pc.wrapping_add(8).wrapping_add(offset));
    None
}

fn exec_arm_coproc_6<E: CpuEnv>(
    core: &mut InterpA32<E>,
    env: &mut E,
    pc: u32,
    opcode: u32,
) -> Option<HaltReason> {
    if (opcode & 0x0FF0_0F00) == 0x0C50_0F00 {
        let op = Cp15PairOp {
            pc,
            opcode,
            opc: (opcode >> 4) & 0xF,
            rt: ((opcode >> 12) & 0xF) as usize,
            rt2: ((opcode >> 16) & 0xF) as usize,
            crm: opcode & 0xF,
        };
        if let Err(halt) = core.exec_cp15_mrrc(env, op) {
            return Some(halt);
        }
        core.set_reg(15, pc.wrapping_add(4));
        return None;
    }
    Some(arm_unsupported(pc, opcode))
}

fn exec_arm_group7<E: CpuEnv>(
    core: &mut InterpA32<E>,
    env: &mut E,
    pc: u32,
    opcode: u32,
) -> Option<HaltReason> {
    if (opcode & 0x0F00_0000) == 0x0F00_0000 {
        let imm24 = opcode & 0x00FF_FFFF;
        core.exclusive = None;
        env.clear_exclusive();
        if imm24 > 0xFFFF {
            return Some(HaltReason::UnsupportedInstruction {
                pc: GuestVAddr::new(u64::from(pc)),
                opcode,
            });
        }
        core.set_reg(15, pc.wrapping_add(4));
        env.add_ticks(1);
        return Some(HaltReason::Svc {
            imm: trunc_u16(imm24),
        });
    }
    if (opcode & 0x0F00_0F10) == 0x0E00_0F10 {
        let is_mrc = (opcode & (1 << 20)) != 0;
        let op = Cp15WordOp {
            pc,
            opcode,
            opc1: (opcode >> 21) & 0x7,
            rt: ((opcode >> 12) & 0xF) as usize,
            crn: (opcode >> 16) & 0xF,
            crm: opcode & 0xF,
            opc2: (opcode >> 5) & 0x7,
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
    Some(arm_unsupported(pc, opcode))
}
