//! Which convergence barriers (`B0..B15`) the threads may still wait on.
//!
//! The CFG builder tells blocks apart by the barriers that the threads hold. Threads that jump out
//! of a region never reach its `BSYNC`, so they would carry its barrier along, and the code where
//! all paths meet would exist once per path. A vote in such a copy counts only the threads that came
//! that way: meshlets went missing because each group of threads numbered its own survivors.

use std::collections::{BTreeMap, BTreeSet};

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

/// Where the threads that wait at each `BSYNC` go on: the targets of the `BSSY`s that some path
/// brings there. The number of the barrier alone does not tell: programs use the same few again and
/// again, and one that was set inside another region would keep the barrier of that region alive.
fn meeting_places(
    insns: &[AmpereInsn],
    returns: &[usize],
    indirect_branches: &BTreeMap<u32, IndirectBranch>,
    budget: &mut IrPassBudget,
) -> Result<BTreeMap<usize, BTreeSet<usize>>, ShaderError> {
    type Held = BTreeSet<(u8, usize)>;
    let flow: Vec<(usize, AmpereInsn, AmpereOpKind)> = insns
        .iter()
        .enumerate()
        .filter(|(_, insn)| !insn.guard().is_always_false())
        .map(|(idx, &insn)| (idx, insn, classify(insn.op12()).kind))
        .filter(|(.., kind)| {
            !matches!(
                kind,
                AmpereOpKind::Plain
                    | AmpereOpKind::Nop
                    | AmpereOpKind::Break
                    | AmpereOpKind::Kill
            )
        })
        .collect();
    let mut held = vec![Held::new(); flow.len()];
    let mut meetings: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
    let mut waiting: BTreeSet<usize> = (0..flow.len()).collect();
    while let Some(at) = waiting.pop_first() {
        budget.visit("ampere_barrier_meetings")?;
        let (Some(&(idx, insn, kind)), Some(here)) = (flow.get(at), held.get(at)) else {
            continue;
        };
        let mut here = here.clone();
        let always = insn.guard().is_always_true() && insn.second_pred().is_always_true();
        let mut next = (!always).then(|| idx.saturating_add(1));
        let mut to: Vec<usize> = Vec::new();
        match kind {
            AmpereOpKind::Bssy => {
                let barrier = barrier_of(&insn);
                here.retain(|&(b, _)| b != barrier);
                here.extend(insn.branch_target(idx).map(|target| (barrier, target)));
                next = Some(idx.saturating_add(1));
            }
            AmpereOpKind::Bsync => {
                let barrier = barrier_of(&insn);
                to.extend(here.iter().filter(|h| h.0 == barrier).map(|h| h.1));
                meetings.entry(idx).or_default().extend(to.iter().copied());
                here.retain(|&(b, _)| b != barrier);
                next = Some(idx.saturating_add(1));
            }
            AmpereOpKind::Bra | AmpereOpKind::Call => to.extend(insn.branch_target(idx)),
            AmpereOpKind::Ret => to.extend(returns),
            AmpereOpKind::Brx => {
                let branch = indirect_branches.get(&insn.offset);
                to.extend(branch.iter().flat_map(|b| b.targets.iter().map(|t| t.1)));
                next = None;
            }
            _ => {}
        }
        for place in to.into_iter().chain(next) {
            let stop = flow.partition_point(|f| f.0 < place);
            if let Some(there) = held.get_mut(stop)
                && !here.is_subset(there)
            {
                there.extend(here.iter().copied());
                waiting.insert(stop);
            }
        }
    }
    Ok(meetings)
}

impl LiveBarriers {
    /// Paths are followed without telling calls apart, so a barrier may count as waited on that no
    /// thread waits on, never the other way round.
    pub(super) fn find(
        insns: &[AmpereInsn],
        indirect_branches: &BTreeMap<u32, IndirectBranch>,
        budget: &mut IrPassBudget,
    ) -> Result<Self, ShaderError> {
        let calls = insns.iter().enumerate();
        let returns: Vec<usize> = calls
            .filter(|(_, insn)| classify(insn.op12()).kind == AmpereOpKind::Call)
            .map(|(idx, _)| idx.saturating_add(1))
            .collect();
        let meetings = meeting_places(insns, &returns, indirect_branches, budget)?;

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
                            let meet = meetings.get(&idx).into_iter().flatten().copied();
                            bit(barrier_of(insn)) | next | live.any(meet)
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
