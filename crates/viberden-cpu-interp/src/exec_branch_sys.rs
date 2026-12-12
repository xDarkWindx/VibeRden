//! Execution of A64 Branches, Exception Generating & System instructions.

use viberden_types::addr::GuestVAddr;
use viberden_types::cpu::{CpuEnv, CpuMemoryFault, Fpcr, Fpsr, Pstate};

use crate::core::{ExecStep, InterpA64};
use crate::decode::{BranchSysInst, SysReg, WritableSysReg};

/// Architectural `DCZID_EL0` value advertising 64-byte `DC ZVA` blocks (`BS = 4` -> `4 << 4 = 64 B`,
/// `DZP = 0` -> `DC ZVA` permitted; aligned with `viberden_types::cpu::DataCacheOp::ZeroByVa`).
pub const DCZID_EL0_64B: u64 = 0x0000_0004;

/// Architectural `CTR_EL0` value advertising 64-byte I/D cache lines compatible with
/// Cortex-A57/A78C (`IminLine = 4`, `DminLine = 4`, `L1Ip = PIPT`, `ERG = 4`, `CWG = 4`).
pub const CTR_EL0_64B: u64 = 0x8444_C004;

/// Writable architectural `FPCR` bit mask (matching `Dynarmic`).
pub(crate) const FPCR_WRITE_MASK: u32 = 0x07C8_9F00;

/// Writable architectural `FPSR` bit mask (matching `Dynarmic`).
pub(crate) const FPSR_WRITE_MASK: u32 = 0x0800_009F;

/// Evaluates an A64 4-bit condition code (`0..=15`) against `pstate` (`NZCV`).
pub(crate) const fn cond_holds(pstate: Pstate, cond: u8) -> bool {
    let base = match cond >> 1 {
        0b000 => pstate.z(),
        0b001 => pstate.c(),
        0b010 => pstate.n(),
        0b011 => pstate.v(),
        0b100 => pstate.c() && !pstate.z(),
        0b101 => pstate.n() == pstate.v(),
        0b110 => !pstate.z() && (pstate.n() == pstate.v()),
        _ => return true,
    };
    if (cond & 1) != 0 { !base } else { base }
}

/// Executes a decoded Branches/System instruction on `core`.
pub(crate) fn execute<E: CpuEnv>(
    core: &mut InterpA64,
    env: &mut E,
    pc: GuestVAddr,
    inst: BranchSysInst,
) -> Result<ExecStep, CpuMemoryFault> {
    let next_seq = GuestVAddr::new(pc.get().wrapping_add(4));
    let step = match inst {
        BranchSysInst::BranchImm { offset, link } => {
            if link {
                core.write_gpr_or_zr(30, next_seq.get());
            }
            ExecStep::NextPc(GuestVAddr::new(pc.get().wrapping_add_signed(offset)))
        }
        BranchSysInst::BranchCond { offset, cond } => {
            if cond_holds(core.ctx().pstate, cond) {
                ExecStep::NextPc(GuestVAddr::new(pc.get().wrapping_add_signed(offset)))
            } else {
                ExecStep::NextPc(next_seq)
            }
        }
        BranchSysInst::CompareBranch {
            offset,
            rt,
            is_64,
            is_nz,
        } => {
            let raw = core.read_gpr_or_zr(rt);
            let val = if is_64 { raw } else { raw & 0xFFFF_FFFF };
            if (val == 0) == is_nz {
                ExecStep::NextPc(next_seq)
            } else {
                ExecStep::NextPc(GuestVAddr::new(pc.get().wrapping_add_signed(offset)))
            }
        }
        BranchSysInst::TestBranch {
            offset,
            rt,
            bit,
            is_nz,
        } => {
            let bit_set = ((core.read_gpr_or_zr(rt).wrapping_shr(bit)) & 1) != 0;
            if bit_set == is_nz {
                ExecStep::NextPc(GuestVAddr::new(pc.get().wrapping_add_signed(offset)))
            } else {
                ExecStep::NextPc(next_seq)
            }
        }
        BranchSysInst::BranchReg { rn, link } => {
            // Read target BEFORE writing X30 so `BLR X30` branches to the original X30.
            let target = core.read_gpr_or_zr(rn);
            if link {
                core.write_gpr_or_zr(30, next_seq.get());
            }
            ExecStep::NextPc(GuestVAddr::new(target))
        }
        BranchSysInst::Svc { imm } => ExecStep::Svc { imm },
        BranchSysInst::Brk { imm } => ExecStep::Breakpoint { imm },
        BranchSysInst::Nop => ExecStep::NextPc(next_seq),
        BranchSysInst::Clrex => {
            core.clear_local_exclusive();
            env.clear_exclusive();
            ExecStep::NextPc(next_seq)
        }
        BranchSysInst::Isb => {
            env.instruction_barrier();
            ExecStep::NextPc(next_seq)
        }
        BranchSysInst::DataCache { op, rt } => {
            let addr = GuestVAddr::new(core.read_gpr_or_zr(rt));
            env.data_cache_op(op, addr)?;
            ExecStep::NextPc(next_seq)
        }
        BranchSysInst::InstCache { op, rt } => {
            let addr = GuestVAddr::new(core.read_gpr_or_zr(rt));
            env.instruction_cache_op(op, addr);
            ExecStep::NextPc(next_seq)
        }
        BranchSysInst::Mrs { rt, reg } => {
            let val = match reg {
                SysReg::TpidrEl0 => core.ctx().tpidr_el0,
                SysReg::TpidrroEl0 => core.ctx().tpidrro_el0,
                SysReg::CntpctEl0 | SysReg::CntvctEl0 => env.cntpct_el0(),
                SysReg::CntfrqEl0 => u64::from(env.cntfrq_el0()),
                SysReg::CtrEl0 => CTR_EL0_64B,
                SysReg::DczidEl0 => DCZID_EL0_64B,
                SysReg::Nzcv => u64::from(core.ctx().pstate.nzcv_bits()),
                SysReg::Fpcr => u64::from(core.ctx().fpcr.raw()),
                SysReg::Fpsr => u64::from(core.ctx().fpsr.raw()),
            };
            core.write_gpr_or_zr(rt, val);
            ExecStep::NextPc(next_seq)
        }
        BranchSysInst::Msr { rt, reg } => {
            execute_msr(core, rt, reg);
            ExecStep::NextPc(next_seq)
        }
    };
    Ok(step)
}

fn execute_msr(core: &mut InterpA64, rt: u8, reg: WritableSysReg) {
    let val = core.read_gpr_or_zr(rt);
    match reg {
        WritableSysReg::TpidrEl0 => core.ctx_mut().tpidr_el0 = val,
        WritableSysReg::Nzcv => {
            let n = (val & u64::from(Pstate::N_BIT)) != 0;
            let z = (val & u64::from(Pstate::Z_BIT)) != 0;
            let c = (val & u64::from(Pstate::C_BIT)) != 0;
            let v = (val & u64::from(Pstate::V_BIT)) != 0;
            let ctx = core.ctx_mut();
            ctx.pstate = ctx.pstate.with_nzcv(n, z, c, v);
        }
        WritableSysReg::Fpcr => {
            let [b0, b1, b2, b3, ..] = val.to_le_bytes();
            let masked = u32::from_le_bytes([b0, b1, b2, b3]) & FPCR_WRITE_MASK;
            core.ctx_mut().fpcr = Fpcr::new(masked);
        }
        WritableSysReg::Fpsr => {
            let [b0, b1, b2, b3, ..] = val.to_le_bytes();
            let masked = u32::from_le_bytes([b0, b1, b2, b3]) & FPSR_WRITE_MASK;
            core.ctx_mut().fpsr = Fpsr::new(masked);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cond_holds_matches_arm_truth_table_exhaustively() {
        for flags in 0u8..16 {
            let n = (flags & 8) != 0;
            let z = (flags & 4) != 0;
            let c = (flags & 2) != 0;
            let v = (flags & 1) != 0;
            let pstate = Pstate::default().with_nzcv(n, z, c, v);

            let expected = [
                z,              // 0x0 EQ
                !z,             // 0x1 NE
                c,              // 0x2 CS/HS
                !c,             // 0x3 CC/LO
                n,              // 0x4 MI
                !n,             // 0x5 PL
                v,              // 0x6 VS
                !v,             // 0x7 VC
                c && !z,        // 0x8 HI
                !c || z,        // 0x9 LS
                n == v,         // 0xA GE
                n != v,         // 0xB LT
                !z && (n == v), // 0xC GT
                z || (n != v),  // 0xD LE
                true,           // 0xE AL
                true,           // 0xF NV
            ];

            for (cond, &want) in expected.iter().enumerate() {
                let cond_u8 = u8::try_from(cond).unwrap_or(0xF);
                assert_eq!(
                    cond_holds(pstate, cond_u8),
                    want,
                    "cond={cond_u8:#x} N={n} Z={z} C={c} V={v}"
                );
            }
        }
    }

    #[test]
    fn msr_fpcr_and_fpsr_mask_writable_architectural_bits_d48() {
        let mut core = InterpA64::new();
        core.ctx_mut().x[0] = 0xFFFF_FFFF_FFFF_FFFF;

        execute_msr(&mut core, 0, WritableSysReg::Fpcr);
        assert_eq!(core.ctx().fpcr.raw(), FPCR_WRITE_MASK);
        assert_eq!(core.ctx().fpcr.raw(), 0x07C8_9F00);

        execute_msr(&mut core, 0, WritableSysReg::Fpsr);
        assert_eq!(core.ctx().fpsr.raw(), FPSR_WRITE_MASK);
        assert_eq!(core.ctx().fpsr.raw(), 0x0800_009F);
    }
}
