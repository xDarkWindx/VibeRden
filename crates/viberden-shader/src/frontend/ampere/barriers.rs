//! Which convergence barriers (`B0..B15`) the threads may still wait on.
//!
//! The CFG builder tells blocks apart by the barriers that the threads hold. Threads that jump out
//! of a region never reach its `BSYNC`, so they would carry its barrier along, and the code where
//! all paths meet would exist once per path. A vote in such a copy counts only the threads that came
//! that way: meshlets went missing because each group of threads numbered its own survivors.

use std::collections::BTreeMap;

use crate::contract::ShaderError;
use crate::frontend::ampere::decode::{AmpereInsn, AmpereOpKind, classify};
use crate::frontend::ampere::jump_table::IndirectBranch;
use crate::ir::IrPassBudget;

/// For each instruction, a bit per barrier that some path from it waits on.
pub(super) struct LiveBarriers(Vec<u16>);

fn barrier_of(insn: &AmpereInsn) -> u8 {
    u8::try_from(insn.bits(16, 4)).unwrap_or(0)
}

const fn bit(barrier: u8) -> u16 {
    1u16.wrapping_shl(barrier as u32)
}

impl LiveBarriers {
    /// Paths are followed without telling calls apart, so a barrier may count as waited on that no
    /// thread waits on, never the other way round.
    pub(super) fn find(
        insns: &[AmpereInsn],
        indirect_branches: &BTreeMap<u32, IndirectBranch>,
        budget: &mut IrPassBudget,
    ) -> Result<Self, ShaderError> {
        let mut returns = Vec::new();
        let mut meetings: BTreeMap<u8, Vec<usize>> = BTreeMap::new();
        for (idx, insn) in insns.iter().enumerate() {
            match classify(insn.op12()).kind {
                AmpereOpKind::Call => returns.push(idx.saturating_add(1)),
                AmpereOpKind::Bssy => meetings
                    .entry(barrier_of(insn))
                    .or_default()
                    .extend(insn.branch_target(idx)),
                _ => {}
            }
        }

        let mut live = Self(vec![0; insns.len()]);
        let mut changed = true;
        while changed {
            changed = false;
            for (idx, insn) in insns.iter().enumerate().rev() {
                budget.visit("ampere_live_barriers")?;
                let next = live.at(idx.saturating_add(1));
                let guard = insn.guard();
                let always = guard.is_always_true() && insn.second_pred().is_always_true();
                let otherwise = if always { 0 } else { next };
                let target = || insn.branch_target(idx).map_or(0, |to| live.at(to));
                let now = if guard.is_always_false() {
                    next
                } else {
                    match classify(insn.op12()).kind {
                        AmpereOpKind::Plain
                        | AmpereOpKind::Nop
                        | AmpereOpKind::Break
                        | AmpereOpKind::Kill => next,
                        AmpereOpKind::Bssy => next & !bit(barrier_of(insn)),
                        AmpereOpKind::Bsync => {
                            let barrier = barrier_of(insn);
                            let meet = meetings.get(&barrier).map_or(&[][..], Vec::as_slice);
                            bit(barrier) | next | live.any(meet.iter().copied())
                        }
                        AmpereOpKind::Bra | AmpereOpKind::Call => target() | otherwise,
                        AmpereOpKind::Ret => live.any(returns.iter().copied()) | otherwise,
                        AmpereOpKind::Brx => indirect_branches
                            .get(&insn.offset)
                            .map_or(0, |b| live.any(b.targets.iter().map(|&(_, to)| to))),
                        AmpereOpKind::Exit | AmpereOpKind::Trap => otherwise,
                    }
                };
                if let Some(slot) = live.0.get_mut(idx)
                    && *slot != now
                {
                    *slot = now;
                    changed = true;
                }
            }
        }
        Ok(live)
    }

    fn at(&self, idx: usize) -> u16 {
        self.0.get(idx).copied().unwrap_or(0)
    }

    fn any(&self, places: impl Iterator<Item = usize>) -> u16 {
        places.fold(0, |live, idx| live | self.at(idx))
    }

    /// Drops the barriers that nothing from `idx` on waits on.
    pub(super) fn retain<T>(&self, idx: usize, held: &mut BTreeMap<u8, T>) {
        let live = self.at(idx);
        held.retain(|&barrier, _| live & bit(barrier) != 0);
    }
}
