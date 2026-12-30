//! Structured CFG builder for Ampere `SM_86`/`SM_87` Independent Thread Scheduling.
//!
//! Handles `BRA`, `BSSY`/`BSYNC` (tracking barrier registers `B0..B15`), `BREAK`, `CALL`/`RET`,
//! `EXIT`, `KILL`, `WARPSYNC`, `NOP`, and `DEPBAR`, lowering arbitrary reachable Ampere control
//! flow into a SPIR-V 1.3 structured PC-dispatch loop backed by function-scope [`LocalVar`]s.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use crate::contract::{ShaderError, ShaderStage, TranslateConfig};
use crate::frontend::ampere::barriers::LiveBarriers;
use crate::frontend::ampere::decode::{AmpereGuard, AmpereInsn, AmpereOpKind, classify};
use crate::frontend::ampere::jump_table::IndirectBranch;
use crate::frontend::ampere::lower::{
    AmpereLowerCtx, AmpereLowerOutput, BlockOriginSummary, CbufOrigin,
};
use crate::frontend::ampere::structurize::{emit_structured_program, try_structurize_cfg};
use crate::header::MaxwellHeader;
use crate::ir::{BlockId, CmpOp, Inst, IrPassBudget, IrType, LocalId, ValueId};

const MAX_CFG_BLOCKS: usize = 4096;
const MAX_CALL_DEPTH: usize = 16;

type BarrierMap = BTreeMap<u8, usize>;
type CallStack = Vec<usize>;
type StateKey = (usize, BarrierMap, CallStack);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CfgTerm {
    Jump(u32),
    Branch {
        guard: AmpereGuard,
        second: AmpereGuard,
        true_pc: u32,
        false_pc: u32,
    },
    Exit,
    CondExit {
        guard: AmpereGuard,
        second: AmpereGuard,
        fall_pc: u32,
    },
    Kill,
    CondKill {
        guard: AmpereGuard,
        second: AmpereGuard,
        fall_pc: u32,
    },
    Indirect {
        reg: u8,
        uniform: bool,
    },
}

pub(super) struct CfgBlock {
    pub(super) body: Vec<AmpereInsn>,
    pub(super) term: CfgTerm,
    indirect: Vec<(u32, u32)>,
    pub(super) control_insns: u32,
}

impl CfgBlock {
    /// The blocks that the jump table of a [`CfgTerm::Indirect`] leads to, each named by itself.
    pub(super) fn indirect_routes(&self) -> Vec<(u32, u32)> {
        self.indirect.iter().map(|&(_, pc)| (pc, pc)).collect()
    }
}

/// Returns `true` when `insns` requires the general structured CFG lowering path rather than the
/// straight-line fast path.
pub(super) fn needs_general_cfg(insns: &[AmpereInsn], demote_to_helper_invocation: bool) -> bool {
    let last_idx = insns.len().saturating_sub(1);
    for (idx, insn) in insns.iter().enumerate() {
        let guard = insn.guard();
        if guard.is_always_false() {
            continue;
        }
        let info = classify(insn.op12());
        match info.kind {
            AmpereOpKind::Bra
            | AmpereOpKind::Bssy
            | AmpereOpKind::Bsync
            | AmpereOpKind::Break
            | AmpereOpKind::Call
            | AmpereOpKind::Ret
            | AmpereOpKind::Brx
            | AmpereOpKind::Trap => return true,
            AmpereOpKind::Exit => {
                let second = insn.second_pred();
                if !guard.is_always_true() || !second.is_always_true() {
                    return true;
                }
                // Trailing unconditional EXIT at the end of a straight-line shader is handled directly.
                if idx != last_idx {
                    return true;
                }
            }
            AmpereOpKind::Kill => {
                if !demote_to_helper_invocation {
                    let second = insn.second_pred();
                    if !guard.is_always_true() || !second.is_always_true() || idx != last_idx {
                        return true;
                    }
                }
            }
            AmpereOpKind::Plain | AmpereOpKind::Nop => {}
        }
    }
    false
}

fn resolve_target(insn: &AmpereInsn, idx: usize, len: usize) -> Result<usize, ShaderError> {
    let target = insn
        .branch_target(idx)
        .ok_or(ShaderError::UnsupportedFeature {
            offset: insn.offset,
            detail: "Ampere branch/convergence target out of bounds or misaligned",
        })?;
    if target >= len {
        return Err(ShaderError::UnsupportedFeature {
            offset: insn.offset,
            detail: "Ampere branch/convergence target out of bounds",
        });
    }
    Ok(target)
}

fn is_skip_call(insns: &[AmpereInsn], idx: usize) -> bool {
    if insns.get(idx).map(|i| i.op12()) != Some(0x944) || idx.saturating_add(2) >= insns.len() {
        return false;
    }
    let Some(next) = insns.get(idx.saturating_add(1)) else {
        return false;
    };
    if next.op12() != 0x947
        || !next.guard().is_always_true()
        || !next.second_pred().is_always_true()
    {
        return false;
    }
    insns
        .get(idx)
        .and_then(|i| i.branch_target(idx))
        .is_some_and(|t| t == idx.saturating_add(2))
}

fn collect_leaders(
    insns: &[AmpereInsn],
    indirect_branches: &BTreeMap<u32, IndirectBranch>,
) -> BTreeSet<usize> {
    let mut leaders = BTreeSet::new();
    leaders.insert(0);
    for branch in indirect_branches.values() {
        for &(_, target_idx) in &branch.targets {
            if target_idx < insns.len() {
                leaders.insert(target_idx);
            }
        }
    }
    for (idx, insn) in insns.iter().enumerate() {
        if insn.guard().is_always_false() {
            continue;
        }
        match classify(insn.op12()).kind {
            AmpereOpKind::Bra | AmpereOpKind::Bssy | AmpereOpKind::Call => {
                if let Some(t) = insn.branch_target(idx)
                    && t < insns.len()
                {
                    leaders.insert(t);
                }
                if idx.saturating_add(1) < insns.len() {
                    leaders.insert(idx.saturating_add(1));
                }
            }
            AmpereOpKind::Bsync
            | AmpereOpKind::Exit
            | AmpereOpKind::Kill
            | AmpereOpKind::Ret
            | AmpereOpKind::Brx
            | AmpereOpKind::Trap
                if idx.saturating_add(1) < insns.len() =>
            {
                leaders.insert(idx.saturating_add(1));
            }
            _ => {}
        }
    }
    leaders
}

/// Builds the CFG block graph from `insns` by walking reachable `(pc, barriers, call_stack)` states,
/// with only the barriers that some path still waits on.
#[expect(
    clippy::too_many_lines,
    reason = "single worklist walking all Ampere ITS control-flow opcodes"
)]
fn build_cfg(
    insns: &[AmpereInsn],
    stage: ShaderStage,
    demote: bool,
    indirect_branches: &BTreeMap<u32, IndirectBranch>,
    budget: &mut IrPassBudget,
) -> Result<Vec<CfgBlock>, ShaderError> {
    let leaders = collect_leaders(insns, indirect_branches);
    let live_barriers = LiveBarriers::find(insns, indirect_branches, budget)?;
    let mut state_to_pc: BTreeMap<StateKey, u32> = BTreeMap::new();
    let mut worklist: VecDeque<(u32, StateKey)> = VecDeque::new();
    let mut blocks: Vec<Option<CfgBlock>> = Vec::new();

    let alloc_state = |mut key: StateKey,
                       state_to_pc: &mut BTreeMap<StateKey, u32>,
                       worklist: &mut VecDeque<(u32, StateKey)>,
                       blocks: &mut Vec<Option<CfgBlock>>,
                       offset: u32|
     -> Result<u32, ShaderError> {
        live_barriers.retain(key.0, &mut key.1);
        if let Some(&pc) = state_to_pc.get(&key) {
            return Ok(pc);
        }
        if blocks.len() >= MAX_CFG_BLOCKS {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "Ampere CFG block limit exceeded",
            });
        }
        let pc = u32::try_from(blocks.len()).unwrap_or(u32::MAX);
        blocks.push(None);
        state_to_pc.insert(key.clone(), pc);
        worklist.push_back((pc, key));
        Ok(pc)
    };

    let init_key: StateKey = (0, BarrierMap::new(), CallStack::new());
    let _ = alloc_state(init_key, &mut state_to_pc, &mut worklist, &mut blocks, 0)?;

    let mut canonical_exit_pc: Option<u32> = None;
    let get_exit_pc = |canonical_exit_pc: &mut Option<u32>,
                       blocks: &mut Vec<Option<CfgBlock>>,
                       offset: u32|
     -> Result<u32, ShaderError> {
        if let Some(pc) = *canonical_exit_pc {
            return Ok(pc);
        }
        if blocks.len() >= MAX_CFG_BLOCKS {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "Ampere CFG block limit exceeded",
            });
        }
        let pc = u32::try_from(blocks.len()).unwrap_or(u32::MAX);
        blocks.push(Some(CfgBlock {
            body: Vec::new(),
            term: CfgTerm::Exit,
            indirect: Vec::new(),
            control_insns: 0,
        }));
        *canonical_exit_pc = Some(pc);
        Ok(pc)
    };

    while let Some((pc, (start_idx, mut barriers, mut call_stack))) = worklist.pop_front() {
        let mut idx = start_idx;
        let mut body = Vec::new();
        let mut indirect = Vec::new();
        let mut control_insns = 0u32;

        let term = loop {
            budget.visit("ampere_cfg_build")?;
            let Some(&insn) = insns.get(idx) else {
                break CfgTerm::Exit;
            };
            if idx != start_idx && leaders.contains(&idx) {
                let next_pc = alloc_state(
                    (idx, barriers, call_stack),
                    &mut state_to_pc,
                    &mut worklist,
                    &mut blocks,
                    insn.offset,
                )?;
                break CfgTerm::Jump(next_pc);
            }

            let guard = insn.guard();
            if guard.is_always_false() {
                control_insns = control_insns.saturating_add(1);
                idx = idx.saturating_add(1);
                continue;
            }

            let info = classify(insn.op12());
            let mut kind = info.kind;
            if kind == AmpereOpKind::Call && is_skip_call(insns, idx) {
                kind = AmpereOpKind::Bra;
            }

            match kind {
                AmpereOpKind::Plain => {
                    body.push(insn);
                    idx = idx.saturating_add(1);
                }
                AmpereOpKind::Nop | AmpereOpKind::Break => {
                    control_insns = control_insns.saturating_add(1);
                    idx = idx.saturating_add(1);
                }
                AmpereOpKind::Bssy => {
                    let target = resolve_target(&insn, idx, insns.len())?;
                    let barrier_id = u8::try_from(insn.bits(16, 4)).unwrap_or(0);
                    barriers.insert(barrier_id, target);
                    control_insns = control_insns.saturating_add(1);
                    idx = idx.saturating_add(1);
                }
                AmpereOpKind::Bsync => {
                    let barrier_id = u8::try_from(insn.bits(16, 4)).unwrap_or(0);
                    let second = insn.second_pred();
                    control_insns = control_insns.saturating_add(1);
                    let target = barriers
                        .remove(&barrier_id)
                        .filter(|&t| t != idx)
                        .unwrap_or_else(|| idx.saturating_add(1));
                    let taken_pc = if target < insns.len() {
                        alloc_state(
                            (target, barriers.clone(), call_stack.clone()),
                            &mut state_to_pc,
                            &mut worklist,
                            &mut blocks,
                            insn.offset,
                        )?
                    } else {
                        get_exit_pc(&mut canonical_exit_pc, &mut blocks, insn.offset)?
                    };
                    if guard.is_always_true() && second.is_always_true() {
                        break CfgTerm::Jump(taken_pc);
                    }
                    let fall_idx = idx.saturating_add(1);
                    let fall_pc = if fall_idx < insns.len() {
                        alloc_state(
                            (fall_idx, barriers, call_stack),
                            &mut state_to_pc,
                            &mut worklist,
                            &mut blocks,
                            insn.offset,
                        )?
                    } else {
                        get_exit_pc(&mut canonical_exit_pc, &mut blocks, insn.offset)?
                    };
                    break CfgTerm::Branch {
                        guard,
                        second,
                        true_pc: taken_pc,
                        false_pc: fall_pc,
                    };
                }
                AmpereOpKind::Bra => {
                    if insn.bits(32, 1) != 0 {
                        return Err(ShaderError::UnsupportedFeature {
                            offset: insn.offset,
                            detail: "Ampere uniform/indirect BRA not supported",
                        });
                    }
                    let target = resolve_target(&insn, idx, insns.len())?;
                    let second = insn.second_pred();
                    control_insns = control_insns.saturating_add(1);
                    if second.is_always_false() {
                        idx = idx.saturating_add(1);
                        continue;
                    }
                    let true_pc = alloc_state(
                        (target, barriers.clone(), call_stack.clone()),
                        &mut state_to_pc,
                        &mut worklist,
                        &mut blocks,
                        insn.offset,
                    )?;
                    if guard.is_always_true() && second.is_always_true() {
                        break CfgTerm::Jump(true_pc);
                    }
                    let fall_idx = idx.saturating_add(1);
                    let false_pc = if fall_idx < insns.len() {
                        alloc_state(
                            (fall_idx, barriers, call_stack),
                            &mut state_to_pc,
                            &mut worklist,
                            &mut blocks,
                            insn.offset,
                        )?
                    } else {
                        get_exit_pc(&mut canonical_exit_pc, &mut blocks, insn.offset)?
                    };
                    break CfgTerm::Branch {
                        guard,
                        second,
                        true_pc,
                        false_pc,
                    };
                }
                AmpereOpKind::Call => {
                    let target = resolve_target(&insn, idx, insns.len())?;
                    let second = insn.second_pred();
                    control_insns = control_insns.saturating_add(1);
                    if second.is_always_false() {
                        idx = idx.saturating_add(1);
                        continue;
                    }
                    if call_stack.len() >= MAX_CALL_DEPTH {
                        return Err(ShaderError::UnsupportedFeature {
                            offset: insn.offset,
                            detail: "Ampere CALL recursion/nesting depth exceeded",
                        });
                    }
                    let ret_idx = idx.saturating_add(1);
                    let mut callee_stack = call_stack.clone();
                    callee_stack.push(ret_idx);
                    let true_pc = alloc_state(
                        (target, barriers.clone(), callee_stack),
                        &mut state_to_pc,
                        &mut worklist,
                        &mut blocks,
                        insn.offset,
                    )?;
                    if guard.is_always_true() && second.is_always_true() {
                        break CfgTerm::Jump(true_pc);
                    }
                    let false_pc = if ret_idx < insns.len() {
                        alloc_state(
                            (ret_idx, barriers, call_stack),
                            &mut state_to_pc,
                            &mut worklist,
                            &mut blocks,
                            insn.offset,
                        )?
                    } else {
                        get_exit_pc(&mut canonical_exit_pc, &mut blocks, insn.offset)?
                    };
                    break CfgTerm::Branch {
                        guard,
                        second,
                        true_pc,
                        false_pc,
                    };
                }
                AmpereOpKind::Ret => {
                    let second = insn.second_pred();
                    control_insns = control_insns.saturating_add(1);
                    if second.is_always_false() {
                        idx = idx.saturating_add(1);
                        continue;
                    }
                    let ret_idx = call_stack.pop().ok_or(ShaderError::UnsupportedFeature {
                        offset: insn.offset,
                        detail: "Ampere RET without matching CALL",
                    })?;
                    let ret_pc = if ret_idx < insns.len() {
                        alloc_state(
                            (ret_idx, barriers.clone(), call_stack.clone()),
                            &mut state_to_pc,
                            &mut worklist,
                            &mut blocks,
                            insn.offset,
                        )?
                    } else {
                        get_exit_pc(&mut canonical_exit_pc, &mut blocks, insn.offset)?
                    };
                    if guard.is_always_true() && second.is_always_true() {
                        break CfgTerm::Jump(ret_pc);
                    }
                    let fall_idx = idx.saturating_add(1);
                    let mut fall_stack = call_stack;
                    fall_stack.push(ret_idx);
                    let fall_pc = if fall_idx < insns.len() {
                        alloc_state(
                            (fall_idx, barriers, fall_stack),
                            &mut state_to_pc,
                            &mut worklist,
                            &mut blocks,
                            insn.offset,
                        )?
                    } else {
                        get_exit_pc(&mut canonical_exit_pc, &mut blocks, insn.offset)?
                    };
                    break CfgTerm::Branch {
                        guard,
                        second,
                        true_pc: ret_pc,
                        false_pc: fall_pc,
                    };
                }
                AmpereOpKind::Brx => {
                    let Some(branch) = indirect_branches.get(&insn.offset) else {
                        return Err(ShaderError::UnsupportedFeature {
                            offset: insn.offset,
                            detail: "Ampere indirect BRX without resolved jump table",
                        });
                    };
                    control_insns = control_insns.saturating_add(1);
                    let mut targets = Vec::with_capacity(branch.targets.len());
                    for &(entry, target_idx) in &branch.targets {
                        let target_pc = alloc_state(
                            (target_idx, barriers.clone(), call_stack.clone()),
                            &mut state_to_pc,
                            &mut worklist,
                            &mut blocks,
                            insn.offset,
                        )?;
                        targets.push((entry, target_pc));
                    }
                    indirect = targets;
                    break CfgTerm::Indirect {
                        reg: branch.register,
                        uniform: branch.uniform,
                    };
                }
                AmpereOpKind::Trap => {
                    // BPT.TRAP (op12 = 0x95C, mode = 4 in words[1]) halts execution on hardware.
                    // Guarded traps terminate only the trap path while the safe path continues.
                    if insn.words[1] != 4 {
                        return Err(ShaderError::UnsupportedFeature {
                            offset: insn.offset,
                            detail: "Ampere unsupported BPT mode (only BPT.TRAP supported)",
                        });
                    }
                    control_insns = control_insns.saturating_add(1);
                    if guard.is_always_true() {
                        break CfgTerm::Exit;
                    }
                    let fall_idx = idx.saturating_add(1);
                    let fall_pc = if fall_idx < insns.len() {
                        alloc_state(
                            (fall_idx, barriers, call_stack),
                            &mut state_to_pc,
                            &mut worklist,
                            &mut blocks,
                            insn.offset,
                        )?
                    } else {
                        get_exit_pc(&mut canonical_exit_pc, &mut blocks, insn.offset)?
                    };
                    break CfgTerm::CondExit {
                        guard,
                        second: AmpereGuard::ALWAYS,
                        fall_pc,
                    };
                }
                AmpereOpKind::Exit => {
                    let second = insn.second_pred();
                    control_insns = control_insns.saturating_add(1);
                    if second.is_always_false() {
                        idx = idx.saturating_add(1);
                        continue;
                    }
                    if guard.is_always_true() && second.is_always_true() {
                        break CfgTerm::Exit;
                    }
                    let fall_idx = idx.saturating_add(1);
                    let fall_pc = if fall_idx < insns.len() {
                        alloc_state(
                            (fall_idx, barriers, call_stack),
                            &mut state_to_pc,
                            &mut worklist,
                            &mut blocks,
                            insn.offset,
                        )?
                    } else {
                        get_exit_pc(&mut canonical_exit_pc, &mut blocks, insn.offset)?
                    };
                    break CfgTerm::CondExit {
                        guard,
                        second,
                        fall_pc,
                    };
                }
                AmpereOpKind::Kill => {
                    if stage != ShaderStage::Fragment {
                        return Err(ShaderError::UnsupportedFeature {
                            offset: insn.offset,
                            detail: "Ampere KILL only valid in Fragment stage",
                        });
                    }
                    let second = insn.second_pred();
                    if second.is_always_false() {
                        control_insns = control_insns.saturating_add(1);
                        idx = idx.saturating_add(1);
                        continue;
                    }
                    if demote {
                        body.push(insn);
                        idx = idx.saturating_add(1);
                        continue;
                    }
                    control_insns = control_insns.saturating_add(1);
                    if guard.is_always_true() && second.is_always_true() {
                        break CfgTerm::Kill;
                    }
                    let fall_idx = idx.saturating_add(1);
                    let fall_pc = if fall_idx < insns.len() {
                        alloc_state(
                            (fall_idx, barriers, call_stack),
                            &mut state_to_pc,
                            &mut worklist,
                            &mut blocks,
                            insn.offset,
                        )?
                    } else {
                        get_exit_pc(&mut canonical_exit_pc, &mut blocks, insn.offset)?
                    };
                    break CfgTerm::CondKill {
                        guard,
                        second,
                        fall_pc,
                    };
                }
            }
        };

        if let Some(slot) = blocks.get_mut(usize::try_from(pc).unwrap_or(usize::MAX)) {
            *slot = Some(CfgBlock {
                body,
                term,
                indirect,
                control_insns,
            });
        }
    }

    let mut out = Vec::with_capacity(blocks.len());
    for opt in blocks {
        out.push(opt.unwrap_or(CfgBlock {
            body: Vec::new(),
            term: CfgTerm::Exit,
            indirect: Vec::new(),
            control_insns: 0,
        }));
    }
    Ok(out)
}

#[derive(Default, Clone, PartialEq, Eq)]
pub(super) struct BlockOriginSnapshot {
    pub(super) regs: BTreeMap<u8, CbufOrigin>,
    pub(super) uregs: BTreeMap<u8, CbufOrigin>,
    pub(super) guarded_regs: BTreeMap<u8, (AmpereGuard, CbufOrigin)>,
    pub(super) guarded_uregs: BTreeMap<u8, (AmpereGuard, CbufOrigin)>,
    /// By `(is uniform, register)`.
    pub(super) sole_guarded: BTreeMap<(bool, u8), CbufOrigin>,
}

fn apply_summary(entry: &BlockOriginSnapshot, summary: &BlockOriginSummary) -> BlockOriginSnapshot {
    let mut out_r = entry.regs.clone();
    for k in &summary.killed_regs {
        out_r.remove(k);
    }
    for (&k, &v) in &summary.gen_regs {
        out_r.insert(k, v);
    }
    let mut out_u = entry.uregs.clone();
    for k in &summary.killed_uregs {
        out_u.remove(k);
    }
    for (&k, &v) in &summary.gen_uregs {
        out_u.insert(k, v);
    }
    let mut out_guarded_regs = entry.guarded_regs.clone();
    out_guarded_regs.retain(|r, (g, _)| {
        !summary.killed_regs.contains(r) && !summary.killed_preds.contains(&g.index)
    });
    for (&k, &v) in &summary.gen_guarded_regs {
        out_guarded_regs.insert(k, v);
    }
    let mut out_guarded_uniform = entry.guarded_uregs.clone();
    out_guarded_uniform.retain(|u, (g, _)| {
        !summary.killed_uregs.contains(u) && !summary.killed_upreds.contains(&g.index)
    });
    for (&k, &v) in &summary.gen_guarded_uregs {
        out_guarded_uniform.insert(k, v);
    }
    let mut out_sole = entry.sole_guarded.clone();
    out_sole.retain(|(uniform, r), _| {
        let killed = if *uniform {
            &summary.killed_uregs
        } else {
            &summary.killed_regs
        };
        !killed.contains(r)
    });
    out_sole.extend(&summary.gen_sole_guarded);
    BlockOriginSnapshot {
        regs: out_r,
        uregs: out_u,
        guarded_regs: out_guarded_regs,
        guarded_uregs: out_guarded_uniform,
        sole_guarded: out_sole,
    }
}

fn merge_origin(a: CbufOrigin, b: CbufOrigin) -> Option<CbufOrigin> {
    if a == b {
        Some(a)
    } else if a.base() == b.base() {
        let (bank, byte_offset) = a.base();
        Some(CbufOrigin::Based { bank, byte_offset })
    } else {
        None
    }
}

fn propagate_block_origins(
    cfg_blocks: &[CfgBlock],
    summaries: &[BlockOriginSummary],
    forward_only: bool,
) -> Vec<BlockOriginSnapshot> {
    let n = cfg_blocks.len();
    let mut entry: Vec<Option<BlockOriginSnapshot>> = vec![None; n];
    if let Some(first) = entry.first_mut() {
        *first = Some(BlockOriginSnapshot::default());
    }
    let mut work: VecDeque<usize> = VecDeque::new();
    work.push_back(0);

    let mut iterations = 0usize;
    let max_iters = n.saturating_mul(16).max(64);
    while let Some(b_idx) = work.pop_front() {
        iterations = iterations.saturating_add(1);
        if iterations > max_iters {
            break;
        }
        let Some(cur_entry) = entry.get(b_idx).and_then(Option::as_ref) else {
            continue;
        };
        let Some(summary) = summaries.get(b_idx) else {
            continue;
        };
        let out_snap = apply_summary(cur_entry, summary);
        let succs: Vec<u32> = match cfg_blocks.get(b_idx).map(|b| b.term) {
            Some(CfgTerm::Jump(t)) => vec![t],
            Some(CfgTerm::Branch {
                true_pc, false_pc, ..
            }) => vec![true_pc, false_pc],
            Some(CfgTerm::CondExit { fall_pc, .. } | CfgTerm::CondKill { fall_pc, .. }) => {
                vec![fall_pc]
            }
            Some(CfgTerm::Indirect { .. }) => cfg_blocks
                .get(b_idx)
                .map_or_default(|b| b.indirect.iter().map(|&(_, pc)| pc).collect()),
            _ => Vec::new(),
        };
        for succ in succs {
            let Ok(s_idx) = usize::try_from(succ) else {
                continue;
            };
            if forward_only && s_idx <= b_idx {
                continue;
            }
            let Some(slot) = entry.get_mut(s_idx) else {
                continue;
            };
            match slot {
                None => {
                    *slot = Some(out_snap.clone());
                    work.push_back(s_idx);
                }
                Some(existing) => {
                    let c1 = merge_origin_map(&mut existing.regs, &out_snap.regs);
                    let c2 = merge_origin_map(&mut existing.uregs, &out_snap.uregs);
                    let c3 = merge_guarded_origin_map(
                        &mut existing.guarded_regs,
                        &out_snap.guarded_regs,
                    );
                    let c4 = merge_guarded_origin_map(
                        &mut existing.guarded_uregs,
                        &out_snap.guarded_uregs,
                    );
                    let c5 = merge_origin_map(&mut existing.sole_guarded, &out_snap.sole_guarded);
                    if c1 || c2 || c3 || c4 || c5 {
                        work.push_back(s_idx);
                    }
                }
            }
        }
    }

    entry.into_iter().map(Option::unwrap_or_default).collect()
}

/// Lowers an Ampere instruction stream with general control flow into a structured SPIR-V 1.3 IR loop.
pub(super) fn lower_general_cfg(
    header: &MaxwellHeader,
    insns: &[AmpereInsn],
    indirect_branches: &BTreeMap<u32, IndirectBranch>,
    config: &TranslateConfig,
) -> Result<AmpereLowerOutput, ShaderError> {
    let mut budget = IrPassBudget::new(config.ir_visit_budget);
    let cfg_blocks = build_cfg(
        insns,
        header.stage,
        config.demote_to_helper_invocation,
        indirect_branches,
        &mut budget,
    )?;

    let structured = try_structurize_cfg(&cfg_blocks);
    let empty_origins: Vec<BlockOriginSnapshot> =
        vec![BlockOriginSnapshot::default(); cfg_blocks.len()];
    let mut known_ssbos: BTreeSet<(u32, u32)> = BTreeSet::new();
    let run_pass = |origins: &[BlockOriginSnapshot],
                    ssbos: &BTreeSet<(u32, u32)>,
                    probing: bool,
                    suppress_live_in_cbuf: bool|
     -> Result<ProgramPass, ShaderError> {
        if let Some(ref ast) = structured {
            emit_structured_program(
                header,
                &cfg_blocks,
                ast,
                config,
                origins,
                ssbos,
                probing,
                suppress_live_in_cbuf,
            )
        } else {
            emit_cfg_program(
                header,
                &cfg_blocks,
                config,
                origins,
                ssbos,
                probing,
                suppress_live_in_cbuf,
            )
        }
    };

    let (probe_out, mut summaries, origin_missing, found_ssbos) =
        run_pass(&empty_origins, &known_ssbos, true, true)?;
    if !origin_missing {
        return Ok(probe_out);
    }
    known_ssbos.extend(found_ssbos);

    // Phase 1: converge forward-edge origins across multi-hop preheader chains (`B0 -> B1 -> loop`)
    // while suppressing in-place live-in cbuf attribution so unpropagated loop induction pointers
    // (`R_ptr += stride_cbuf`) never poison `known_ssbos` with stride offsets.
    let mut cur_origins = propagate_block_origins(&cfg_blocks, &summaries, true);
    for _ in 0..3 {
        let (_, next_summaries, _, more_ssbos) = run_pass(&cur_origins, &known_ssbos, true, true)?;
        let prev_ssbo_len = known_ssbos.len();
        known_ssbos.extend(more_ssbos);
        summaries = next_summaries;
        let next_fwd = propagate_block_origins(&cfg_blocks, &summaries, true);
        if next_fwd == cur_origins && known_ssbos.len() == prev_ssbo_len {
            break;
        }
        cur_origins = next_fwd;
    }

    // Phase 2: sound fixed point over ALL CFG edges (including back-edges). All incoming loop
    // pointer origins are now populated, so epilogue `IADD3 Rd, Roff, c[0][ptr], Rd` where `Rd`
    // is a scalar live-in resolves cleanly.
    cur_origins = propagate_block_origins(&cfg_blocks, &summaries, false);
    for _ in 0..4 {
        let (out, next_summaries, still_missing, more_ssbos) =
            run_pass(&cur_origins, &known_ssbos, true, false)?;
        let prev_ssbo_len = known_ssbos.len();
        known_ssbos.extend(more_ssbos);
        summaries = next_summaries;
        let sound_origins = propagate_block_origins(&cfg_blocks, &summaries, false);
        if !still_missing && sound_origins == cur_origins {
            return Ok(out);
        }
        if sound_origins == cur_origins && known_ssbos.len() == prev_ssbo_len {
            break;
        }
        cur_origins = sound_origins;
    }

    let propagated = propagate_block_origins(&cfg_blocks, &summaries, false);
    let (final_out, _, _, _) = run_pass(&propagated, &known_ssbos, false, false)?;
    Ok(final_out)
}

fn merge_origin_map<K: Copy + Ord>(
    dst: &mut BTreeMap<K, CbufOrigin>,
    src: &BTreeMap<K, CbufOrigin>,
) -> bool {
    let mut changed = false;
    let updates: Vec<(K, Option<CbufOrigin>)> = dst
        .iter()
        .filter_map(|(&k, &v)| match src.get(&k) {
            Some(&sv) => {
                let merged = merge_origin(v, sv);
                if merged == Some(v) {
                    None
                } else {
                    Some((k, merged))
                }
            }
            None => Some((k, None)),
        })
        .collect();
    for (k, next) in updates {
        match next {
            Some(v) => {
                dst.insert(k, v);
            }
            None => {
                dst.remove(&k);
            }
        }
        changed = true;
    }
    changed
}

fn merge_guarded_origin_map(
    dst: &mut BTreeMap<u8, (AmpereGuard, CbufOrigin)>,
    src: &BTreeMap<u8, (AmpereGuard, CbufOrigin)>,
) -> bool {
    let mut changed = false;
    let updates: Vec<(u8, Option<(AmpereGuard, CbufOrigin)>)> = dst
        .iter()
        .filter_map(|(&k, &(g, v))| match src.get(&k) {
            Some(&(sg, sv)) if sg == g => {
                let merged = merge_origin(v, sv).map(|m| (g, m));
                if merged == Some((g, v)) {
                    None
                } else {
                    Some((k, merged))
                }
            }
            _ => Some((k, None)),
        })
        .collect();
    for (k, next) in updates {
        match next {
            Some(v) => {
                dst.insert(k, v);
            }
            None => {
                dst.remove(&k);
            }
        }
        changed = true;
    }
    changed
}

/// One lowering pass over a whole program: its output, what each block does to the tracked origins,
/// whether a live-in cbuf origin was read, and the SSBO bases proven so far.
pub(super) type ProgramPass = (
    AmpereLowerOutput,
    Vec<BlockOriginSummary>,
    bool,
    BTreeSet<(u32, u32)>,
);

fn emit_cfg_program(
    header: &MaxwellHeader,
    cfg_blocks: &[CfgBlock],
    config: &TranslateConfig,
    entry_origins: &[BlockOriginSnapshot],
    known_ssbos: &BTreeSet<(u32, u32)>,
    probing: bool,
    suppress_live_in_cbuf: bool,
) -> Result<ProgramPass, ShaderError> {
    let mut ctx = AmpereLowerCtx::new_for_cfg(header, config);
    ctx.open_passthrough(config.geometry_passthrough);
    ctx.probing_origins = probing;
    ctx.suppress_live_in_cbuf = suppress_live_in_cbuf;
    ctx.known_ssbos.clone_from(known_ssbos);

    let entry_block = ctx.cur_block;
    let pc_local = ctx.program.new_local(IrType::U32);
    let loop_header = ctx.program.new_block();
    let loop_body = ctx.program.new_block();
    let switch_default = ctx.program.new_block();

    let mut case_blocks: Vec<(u32, BlockId)> = Vec::with_capacity(cfg_blocks.len());
    for pc in 0..cfg_blocks.len() {
        let blk = ctx.program.reserve_block_id();
        case_blocks.push((u32::try_from(pc).unwrap_or(u32::MAX), blk));
    }
    let switch_merge = ctx.program.reserve_block_id();
    let loop_continue = ctx.program.reserve_block_id();
    let loop_merge = ctx.program.reserve_block_id();

    // Loop header: while pc != u32::MAX
    ctx.cur_block = loop_header;
    let pc_val = ctx.emit(Some(IrType::U32), Inst::LoadLocal(pc_local));
    let done_val = ctx.const_u32(u32::MAX);
    let keep_running = ctx.emit(
        Some(IrType::U1),
        Inst::CmpU32 {
            op: CmpOp::Ne,
            signed: false,
            lhs: pc_val,
            rhs: done_val,
        },
    );
    ctx.emit(
        None,
        Inst::LoopCondBranch {
            cond: keep_running,
            body_block: loop_body,
            merge_block: loop_merge,
            continue_block: loop_continue,
        },
    );

    // Loop body: switch(pc)
    ctx.cur_block = loop_body;
    ctx.emit(
        None,
        Inst::Switch {
            selector: pc_val,
            default_block: switch_default,
            merge_block: switch_merge,
            targets: case_blocks.clone(),
        },
    );

    // Default case: exit cleanly
    ctx.cur_block = switch_default;
    let done_def = ctx.const_u32(u32::MAX);
    ctx.emit(
        None,
        Inst::StoreLocal {
            local: pc_local,
            value: done_def,
        },
    );
    ctx.emit(None, Inst::Branch(switch_merge));

    let mut decoded_count = 0u32;
    let mut summaries = Vec::with_capacity(cfg_blocks.len());

    for (idx, cfg_blk) in cfg_blocks.iter().enumerate() {
        let Some(&(_, blk_id)) = case_blocks.get(idx) else {
            continue;
        };
        ctx.program.push_block(blk_id);
        ctx.cur_block = blk_id;
        let orig = entry_origins.get(idx).cloned().unwrap_or_default();
        ctx.begin_cfg_block(orig);
        decoded_count = decoded_count.saturating_add(cfg_blk.control_insns);

        for insn in &cfg_blk.body {
            decoded_count = decoded_count.saturating_add(1);
            ctx.lower_instruction(insn)?;
        }

        let summary = ctx.take_block_origin_summary();
        summaries.push(summary);
        emit_cfg_terminator(&mut ctx, cfg_blk, pc_local, switch_merge);
    }

    // Switch merge -> loop continue -> loop header; loop merge -> Return.
    ctx.program.push_block(switch_merge);
    ctx.cur_block = switch_merge;
    ctx.emit(None, Inst::Branch(loop_continue));

    ctx.program.push_block(loop_continue);
    ctx.cur_block = loop_continue;
    ctx.emit(None, Inst::Branch(loop_header));

    ctx.program.push_block(loop_merge);
    ctx.cur_block = loop_merge;
    ctx.emit(None, Inst::Return);

    // Populate entry block last so only touched locals are initialized.
    ctx.cur_block = entry_block;
    ctx.init_cfg_entry_locals(Some(pc_local), loop_header);
    ctx.copy_vertices_on_exits(loop_header)?;

    let origin_missing = ctx.origin_missing;
    let found_ssbos = std::mem::take(&mut ctx.known_ssbos);
    let unknown_opcodes_mitigated = ctx.unknown_mitigated;
    let out = AmpereLowerOutput {
        program: ctx.into_program(),
        instructions_decoded: decoded_count,
        unknown_opcodes_mitigated,
    };
    Ok((out, summaries, origin_missing, found_ssbos))
}

/// Flushes `block` and finds the block that its jump table leads to, or `none` when the table has
/// no entry for the value.
pub(super) fn emit_indirect_target(
    ctx: &mut AmpereLowerCtx<'_>,
    block: &CfgBlock,
    none: u32,
) -> ValueId {
    let value = match block.term {
        CfgTerm::Indirect { reg, uniform: true } => ctx.read_ur(reg),
        CfgTerm::Indirect { reg, .. } => ctx.read_u32(reg),
        _ => ctx.const_u32(none),
    };
    ctx.flush_dirty_locals();
    let mut next_pc = ctx.const_u32(none);
    for &(entry, target_pc) in &block.indirect {
        let entry_val = ctx.const_u32(entry);
        let pc_val = ctx.const_u32(target_pc);
        let cond = ctx.emit(
            Some(IrType::U1),
            Inst::CmpU32 {
                op: CmpOp::Eq,
                signed: false,
                lhs: value,
                rhs: entry_val,
            },
        );
        next_pc = ctx.emit(
            Some(IrType::U32),
            Inst::Select {
                cond,
                if_true: pc_val,
                if_false: next_pc,
                ty: IrType::U32,
            },
        );
    }
    next_pc
}

fn emit_cfg_terminator(
    ctx: &mut AmpereLowerCtx<'_>,
    block: &CfgBlock,
    pc_local: LocalId,
    switch_merge: BlockId,
) {
    match block.term {
        CfgTerm::Jump(dst) => {
            ctx.flush_dirty_locals();
            let dst_val = ctx.const_u32(dst);
            ctx.emit(
                None,
                Inst::StoreLocal {
                    local: pc_local,
                    value: dst_val,
                },
            );
            ctx.emit(None, Inst::Branch(switch_merge));
        }
        CfgTerm::Branch {
            guard,
            second,
            true_pc,
            false_pc,
        } => {
            let cond = ctx.eval_combined_pred(guard, second);
            ctx.flush_dirty_locals();
            let t_val = ctx.const_u32(true_pc);
            let f_val = ctx.const_u32(false_pc);
            let next_pc = ctx.emit(
                Some(IrType::U32),
                Inst::Select {
                    cond,
                    if_true: t_val,
                    if_false: f_val,
                    ty: IrType::U32,
                },
            );
            ctx.emit(
                None,
                Inst::StoreLocal {
                    local: pc_local,
                    value: next_pc,
                },
            );
            ctx.emit(None, Inst::Branch(switch_merge));
        }
        CfgTerm::Exit => {
            ctx.flush_dirty_locals();
            ctx.emit_fragment_outputs();
            let done = ctx.const_u32(u32::MAX);
            ctx.emit(
                None,
                Inst::StoreLocal {
                    local: pc_local,
                    value: done,
                },
            );
            ctx.emit(None, Inst::Branch(switch_merge));
        }
        CfgTerm::CondExit {
            guard,
            second,
            fall_pc,
        } => {
            let cond = ctx.eval_combined_pred(guard, second);
            ctx.flush_dirty_locals();
            let exit_blk = ctx.program.new_block();
            let fall_blk = ctx.program.new_block();
            let join_blk = ctx.program.reserve_block_id();
            ctx.emit(
                None,
                Inst::CondBranch {
                    cond,
                    true_block: exit_blk,
                    false_block: fall_blk,
                    merge_block: join_blk,
                },
            );

            ctx.cur_block = exit_blk;
            ctx.emit_fragment_outputs();
            let done = ctx.const_u32(u32::MAX);
            ctx.emit(
                None,
                Inst::StoreLocal {
                    local: pc_local,
                    value: done,
                },
            );
            ctx.emit(None, Inst::Branch(join_blk));

            ctx.cur_block = fall_blk;
            let fall_val = ctx.const_u32(fall_pc);
            ctx.emit(
                None,
                Inst::StoreLocal {
                    local: pc_local,
                    value: fall_val,
                },
            );
            ctx.emit(None, Inst::Branch(join_blk));

            ctx.program.push_block(join_blk);
            ctx.cur_block = join_blk;
            ctx.emit(None, Inst::Branch(switch_merge));
        }
        CfgTerm::Kill => {
            ctx.emit(None, Inst::Discard);
        }
        CfgTerm::CondKill {
            guard,
            second,
            fall_pc,
        } => {
            let cond = ctx.eval_combined_pred(guard, second);
            ctx.flush_dirty_locals();
            let kill_blk = ctx.program.new_block();
            let fall_blk = ctx.program.new_block();
            let join_blk = ctx.program.reserve_block_id();
            ctx.emit(
                None,
                Inst::CondBranch {
                    cond,
                    true_block: kill_blk,
                    false_block: fall_blk,
                    merge_block: join_blk,
                },
            );

            ctx.cur_block = kill_blk;
            ctx.emit(None, Inst::Discard);

            ctx.cur_block = fall_blk;
            let fall_val = ctx.const_u32(fall_pc);
            ctx.emit(
                None,
                Inst::StoreLocal {
                    local: pc_local,
                    value: fall_val,
                },
            );
            ctx.emit(None, Inst::Branch(join_blk));

            ctx.program.push_block(join_blk);
            ctx.cur_block = join_blk;
            ctx.emit(None, Inst::Branch(switch_merge));
        }
        CfgTerm::Indirect { .. } => {
            let next_pc = emit_indirect_target(ctx, block, u32::MAX);
            ctx.emit(
                None,
                Inst::StoreLocal {
                    local: pc_local,
                    value: next_pc,
                },
            );
            ctx.emit(None, Inst::Branch(switch_merge));
        }
    }
}
