//! General structured Maxwell `SM_53` CFG lowering (`PBK`/`BRK`, `SSY`/`SYNC`, `PCNT`/`CONT`,
//! loops, duplicate/overlapping `BRA`, and scheduling-word-aligned targets).
//!
//! Lowers arbitrary reachable Maxwell control flow into a SPIR-V 1.3 structured PC-dispatch loop
//! backed by function-scope [`LocalVar`]s (`OpVariable Function`), so every block satisfies
//! SPIR-V structured CFG dominance without exponential code duplication.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use crate::contract::{ShaderError, ShaderStage, ShaderUnknownOpcodePolicy, TranslateConfig};
use crate::frontend::maxwell::bundle::DecodedWord;
use crate::frontend::maxwell::decode::{MaxwellOpcode, MaxwellPredicate, decode_instruction};
use crate::frontend::maxwell::jump_table::{IndirectBranch, indirect_branches};
use crate::frontend::maxwell::lower::{LowerCtx, MaxwellLowerOutput, check_flow_test};
use crate::frontend::maxwell::reg_origin::{self, BlockFlow, EntryOrigins};
use crate::frontend::structurize::{
    CfgShapeTerm, NO_ROUTE, RouteVar, StructuredNode, try_structurize,
};
use crate::header::MaxwellHeader;
use crate::ir::{BlockId, CmpOp, Inst, IrPassBudget, IrType, LocalId, ValueId};

const MAX_CONV_STACK_DEPTH: usize = 32;
const MAX_CFG_BLOCKS: usize = 4096;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum ConvTokenKind {
    Pbk,
    Ssy,
    Pcnt,
    Pret,
    Pexit,
    Plongjmp,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct ConvToken {
    kind: ConvTokenKind,
    target_idx: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CfgTerm {
    Jump(u32),
    Branch {
        pred: MaxwellPredicate,
        true_pc: u32,
        false_pc: u32,
    },
    Exit,
    CondExit {
        pred: MaxwellPredicate,
        fall_pc: u32,
    },
    Kill,
    /// Goes to the block [`CfgBlock::indirect`] pairs with the value of the register.
    Indirect {
        register: u8,
    },
}

struct CfgBlock {
    body_words: Vec<DecodedWord>,
    term: CfgTerm,
    /// `(register value, block)` pairs of a [`CfgTerm::Indirect`].
    indirect: Vec<(u32, u32)>,
    unknown_mitigated: u32,
    control_insns: u32,
}

/// Returns `true` when `words` requires the general CFG lowering path rather than the
/// straight-line / simple non-overlapping forward-`BRA` fast path.
pub(super) fn needs_general_cfg(words: &[DecodedWord], demote_to_helper_invocation: bool) -> bool {
    let mut branch_targets: BTreeSet<u32> = BTreeSet::new();
    let mut open_ends: Vec<u32> = Vec::new();
    let mut reachable = true;

    for &word in words {
        if branch_targets.contains(&word.offset) {
            reachable = true;
        }
        if !reachable {
            continue;
        }
        if let Ok(decoded) = decode_instruction(word.offset, word.raw)
            && !decoded.pred.is_always_false()
        {
            match decoded.opcode {
                MaxwellOpcode::Pbk
                | MaxwellOpcode::Brk
                | MaxwellOpcode::Ssy
                | MaxwellOpcode::Sync
                | MaxwellOpcode::Pcnt
                | MaxwellOpcode::Cont
                | MaxwellOpcode::Pret
                | MaxwellOpcode::Ret
                | MaxwellOpcode::Cal
                | MaxwellOpcode::Jcal
                | MaxwellOpcode::Jmp
                | MaxwellOpcode::Brx
                | MaxwellOpcode::Jmx
                | MaxwellOpcode::Pexit
                | MaxwellOpcode::Plongjmp
                | MaxwellOpcode::Longjmp => return true,
                MaxwellOpcode::Bra => {
                    if (word.raw & 0x20) != 0 {
                        return false;
                    }
                    let flow = word.raw & 0x1F;
                    if flow == 0x00 {
                        return true;
                    }
                    if flow != 0x0F {
                        return true;
                    }
                    let Some(target_off) = raw_bra_target_forward(word) else {
                        return true;
                    };
                    if target_off.is_multiple_of(32) {
                        return true;
                    }
                    if open_ends
                        .iter()
                        .any(|&end| word.offset < end && end <= target_off)
                    {
                        return true;
                    }
                    open_ends.push(target_off);
                    branch_targets.insert(target_off);
                    if decoded.pred.is_always_true() {
                        reachable = false;
                    }
                }
                MaxwellOpcode::Exit
                    if decoded.pred.is_always_true() && (word.raw & 0x1F) == 0x0F =>
                {
                    reachable = false;
                }
                MaxwellOpcode::Kil
                    if !demote_to_helper_invocation
                        && decoded.pred.is_always_true()
                        && (word.raw & 0x1F) == 0x0F =>
                {
                    reachable = false;
                }
                _ => {}
            }
        }
    }
    false
}

/// Computes `Some(target_off)` iff `word` is a strictly forward, non-negative `u32` target.
fn raw_bra_target_forward(word: DecodedWord) -> Option<u32> {
    let raw_off = u32::try_from((word.raw >> 20) & 0x00FF_FFFF).unwrap_or(0);
    let signed_off = if (raw_off & 0x0080_0000) != 0 {
        i64::from(raw_off).saturating_sub(0x0100_0000)
    } else {
        i64::from(raw_off)
    };
    let target = i64::from(word.offset)
        .saturating_add(8)
        .saturating_add(signed_off);
    if target <= i64::from(word.offset) {
        return None;
    }
    u32::try_from(target).ok()
}

/// Decodes a relative 24-bit branch/convergence target, rejecting `is_cbuf`, OOB/unaligned
/// offsets, and aligning scheduling-word boundaries (`target % 32 == 0 => target += 8`).
fn compute_branch_target(
    word: DecodedWord,
    offset_to_idx: &BTreeMap<u32, usize>,
) -> Result<usize, ShaderError> {
    if (word.raw & 0x20) != 0 {
        return Err(ShaderError::UnsupportedFeature {
            offset: word.offset,
            detail: "indirect cbuf branch or convergence target not supported",
        });
    }
    let raw_off = u32::try_from((word.raw >> 20) & 0x00FF_FFFF).unwrap_or(0);
    let signed_off = if (raw_off & 0x0080_0000) != 0 {
        i64::from(raw_off).saturating_sub(0x0100_0000)
    } else {
        i64::from(raw_off)
    };
    let target = i64::from(word.offset)
        .saturating_add(8)
        .saturating_add(signed_off);
    let mut target_u32 = u32::try_from(target).map_err(|_| ShaderError::UnsupportedFeature {
        offset: word.offset,
        detail: "branch target out of bounds or unaligned",
    })?;
    if !target_u32.is_multiple_of(8) {
        return Err(ShaderError::UnsupportedFeature {
            offset: word.offset,
            detail: "branch target out of bounds or unaligned",
        });
    }
    if target_u32.is_multiple_of(32) {
        target_u32 = target_u32.saturating_add(8);
    }
    offset_to_idx
        .get(&target_u32)
        .copied()
        .ok_or(ShaderError::UnsupportedFeature {
            offset: word.offset,
            detail: "branch target offset did not match any instruction",
        })
}

fn compute_abs_branch_target(
    word: DecodedWord,
    offset_to_idx: &BTreeMap<u32, usize>,
) -> Result<usize, ShaderError> {
    if (word.raw & 0x20) != 0 {
        return Err(ShaderError::UnsupportedFeature {
            offset: word.offset,
            detail: "indirect cbuf branch or convergence target not supported",
        });
    }
    let mut target_u32 = u32::try_from((word.raw >> 20) & 0xFFFF_FFFF).unwrap_or(0);
    if !target_u32.is_multiple_of(8) {
        return Err(ShaderError::UnsupportedFeature {
            offset: word.offset,
            detail: "branch target out of bounds or unaligned",
        });
    }
    if target_u32.is_multiple_of(32) {
        target_u32 = target_u32.saturating_add(8);
    }
    offset_to_idx
        .get(&target_u32)
        .copied()
        .ok_or(ShaderError::UnsupportedFeature {
            offset: word.offset,
            detail: "branch target offset did not match any instruction",
        })
}

fn collect_leaders(words: &[DecodedWord], offset_to_idx: &BTreeMap<u32, usize>) -> BTreeSet<usize> {
    let mut leaders = BTreeSet::new();
    for &word in words {
        if let Ok(decoded) = decode_instruction(word.offset, word.raw)
            && !decoded.pred.is_always_false()
        {
            if matches!(
                decoded.opcode,
                MaxwellOpcode::Bra
                    | MaxwellOpcode::Pbk
                    | MaxwellOpcode::Ssy
                    | MaxwellOpcode::Pcnt
                    | MaxwellOpcode::Pret
                    | MaxwellOpcode::Pexit
                    | MaxwellOpcode::Plongjmp
                    | MaxwellOpcode::Cal
            ) && let Ok(tgt) = compute_branch_target(word, offset_to_idx)
            {
                leaders.insert(tgt);
            } else if matches!(decoded.opcode, MaxwellOpcode::Jmp | MaxwellOpcode::Jcal)
                && let Ok(tgt) = compute_abs_branch_target(word, offset_to_idx)
            {
                leaders.insert(tgt);
            }
        }
    }
    leaders
}

type BlockKey = (usize, Vec<ConvToken>);

struct CfgDiscoverer<'a> {
    stage: ShaderStage,
    demote_to_helper_invocation: bool,
    words: &'a [DecodedWord],
    offset_to_idx: &'a BTreeMap<u32, usize>,
    leaders: &'a BTreeSet<usize>,
    indirect: &'a BTreeMap<u32, IndirectBranch>,
    policy: ShaderUnknownOpcodePolicy,
    budget: IrPassBudget,
    key_to_pc: BTreeMap<BlockKey, u32>,
    queue: VecDeque<(u32, BlockKey)>,
    blocks: Vec<Option<CfgBlock>>,
}

impl CfgDiscoverer<'_> {
    fn intern_block(&mut self, key: BlockKey, offset: u32) -> Result<u32, ShaderError> {
        if let Some(&pc) = self.key_to_pc.get(&key) {
            return Ok(pc);
        }
        if self.blocks.len() >= MAX_CFG_BLOCKS {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "CFG basic block limit exceeded",
            });
        }
        let pc = u32::try_from(self.blocks.len()).unwrap_or(u32::MAX);
        self.key_to_pc.insert(key.clone(), pc);
        self.blocks.push(None);
        self.queue.push_back((pc, key));
        Ok(pc)
    }

    fn discover_all(mut self) -> Result<Vec<CfgBlock>, ShaderError> {
        let _ = self.intern_block((0, Vec::new()), 0)?;
        while let Some((pc, (start_idx, stack))) = self.queue.pop_front() {
            let blk = self.build_one_block(start_idx, stack)?;
            if let Some(slot) = self.blocks.get_mut(usize::try_from(pc).unwrap_or(0)) {
                *slot = Some(blk);
            }
        }
        let out: Vec<CfgBlock> = self.blocks.into_iter().flatten().collect();
        Ok(out)
    }

    fn intern_indirect_targets(
        &mut self,
        word: DecodedWord,
        stack: &[ConvToken],
    ) -> Result<Vec<(u32, u32)>, ShaderError> {
        let indirect = self.indirect;
        let Some(branch) = indirect.get(&word.offset) else {
            return Ok(Vec::new());
        };
        branch
            .targets
            .iter()
            .map(|&(entry, idx)| {
                Ok((
                    entry,
                    self.intern_block((idx, stack.to_vec()), word.offset)?,
                ))
            })
            .collect()
    }

    fn intern_fallthrough_or_exit(
        &mut self,
        next_idx: usize,
        stack: Vec<ConvToken>,
        offset: u32,
    ) -> Result<u32, ShaderError> {
        if next_idx >= self.words.len() {
            // Canonical fall-off Exit block so predicated fall-off still emits fragment outputs.
            return self.intern_block((self.words.len(), Vec::new()), offset);
        }
        self.intern_block((next_idx, stack), offset)
    }

    fn build_one_block(
        &mut self,
        start_idx: usize,
        mut stack: Vec<ConvToken>,
    ) -> Result<CfgBlock, ShaderError> {
        let mut body_words = Vec::new();
        let mut unknown_mitigated = 0u32;
        let mut control_insns = 0u32;
        let mut idx = start_idx;

        while let Some(&word) = self.words.get(idx) {
            self.budget.visit("maxwell_cfg")?;
            if idx > start_idx && self.leaders.contains(&idx) {
                let dst = self.intern_block((idx, stack), word.offset)?;
                return Ok(CfgBlock {
                    body_words,
                    term: CfgTerm::Jump(dst),
                    indirect: Vec::new(),
                    unknown_mitigated,
                    control_insns,
                });
            }

            let insn = match decode_instruction(word.offset, word.raw) {
                Ok(i) => i,
                Err(ShaderError::UnknownOpcode { offset, word: raw }) => match self.policy {
                    ShaderUnknownOpcodePolicy::Exact => {
                        return Err(ShaderError::UnknownOpcode { offset, word: raw });
                    }
                    ShaderUnknownOpcodePolicy::ZeroNop => {
                        unknown_mitigated = unknown_mitigated.saturating_add(1);
                        idx = idx.saturating_add(1);
                        continue;
                    }
                },
                Err(other) => return Err(other),
            };

            if insn.pred.is_always_false() {
                control_insns = control_insns.saturating_add(1);
                idx = idx.saturating_add(1);
                continue;
            }

            if let Some(term) = self.step_control_insn(
                idx,
                word,
                insn.opcode,
                insn.pred,
                &mut stack,
                &mut body_words,
                &mut control_insns,
            )? {
                let indirect = match term {
                    CfgTerm::Indirect { .. } => self.intern_indirect_targets(word, &stack)?,
                    _ => Vec::new(),
                };
                return Ok(CfgBlock {
                    body_words,
                    term,
                    indirect,
                    unknown_mitigated,
                    control_insns,
                });
            }
            idx = idx.saturating_add(1);
        }

        Ok(CfgBlock {
            body_words,
            term: CfgTerm::Exit,
            indirect: Vec::new(),
            unknown_mitigated,
            control_insns,
        })
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal CFG block step updates stack, body, and decoded counter in place"
    )]
    fn step_control_insn(
        &mut self,
        idx: usize,
        word: DecodedWord,
        opcode: MaxwellOpcode,
        pred: MaxwellPredicate,
        stack: &mut Vec<ConvToken>,
        body_words: &mut Vec<DecodedWord>,
        control_insns: &mut u32,
    ) -> Result<Option<CfgTerm>, ShaderError> {
        let next_idx = idx.saturating_add(1);
        match opcode {
            MaxwellOpcode::Pbk
            | MaxwellOpcode::Ssy
            | MaxwellOpcode::Pcnt
            | MaxwellOpcode::Pret
            | MaxwellOpcode::Pexit
            | MaxwellOpcode::Plongjmp => {
                let target_idx = compute_branch_target(word, self.offset_to_idx)?;
                if stack.len() >= MAX_CONV_STACK_DEPTH {
                    return Err(ShaderError::UnsupportedFeature {
                        offset: word.offset,
                        detail: "convergence stack depth exceeded",
                    });
                }
                let kind = match opcode {
                    MaxwellOpcode::Pbk => ConvTokenKind::Pbk,
                    MaxwellOpcode::Ssy => ConvTokenKind::Ssy,
                    MaxwellOpcode::Pcnt => ConvTokenKind::Pcnt,
                    MaxwellOpcode::Pexit => ConvTokenKind::Pexit,
                    MaxwellOpcode::Plongjmp => ConvTokenKind::Plongjmp,
                    _ => ConvTokenKind::Pret,
                };
                stack.push(ConvToken { kind, target_idx });
                *control_insns = control_insns.saturating_add(1);
                Ok(None)
            }
            MaxwellOpcode::Bra => {
                if (word.raw & 0x20) != 0 {
                    return Err(ShaderError::UnsupportedFeature {
                        offset: word.offset,
                        detail: "indirect cbuf branch or convergence target not supported",
                    });
                }
                *control_insns = control_insns.saturating_add(1);
                if !check_flow_test(word.raw, word.offset, "BRA non-T/F flow_test not supported")? {
                    return Ok(None);
                }
                let pred = pred.with_flow_test(word.raw);
                let target_idx = compute_branch_target(word, self.offset_to_idx)?;
                let true_pc = self.intern_block((target_idx, stack.clone()), word.offset)?;
                if pred.is_always_true() {
                    Ok(Some(CfgTerm::Jump(true_pc)))
                } else {
                    let false_pc =
                        self.intern_fallthrough_or_exit(next_idx, stack.clone(), word.offset)?;
                    Ok(Some(CfgTerm::Branch {
                        pred,
                        true_pc,
                        false_pc,
                    }))
                }
            }
            MaxwellOpcode::Jmp => Err(ShaderError::UnsupportedFeature {
                offset: word.offset,
                detail: "absolute JMP branch not supported without program base",
            }),
            MaxwellOpcode::Cal => self.step_cal_insn(idx, word, opcode, pred, stack, control_insns),
            MaxwellOpcode::Jcal => Err(ShaderError::UnsupportedFeature {
                offset: word.offset,
                detail: "absolute JCAL call not supported without program base",
            }),
            MaxwellOpcode::Brx => {
                *control_insns = control_insns.saturating_add(1);
                let conditional = !pred.with_flow_test(word.raw).is_always_true();
                match self.indirect.get(&word.offset) {
                    Some(branch) if !conditional => Ok(Some(CfgTerm::Indirect {
                        register: branch.register,
                    })),
                    Some(_) => Err(ShaderError::UnsupportedFeature {
                        offset: word.offset,
                        detail: "conditional BRX not supported",
                    }),
                    None => Err(ShaderError::UnsupportedFeature {
                        offset: word.offset,
                        detail: "BRX jump table not found",
                    }),
                }
            }
            MaxwellOpcode::Jmx => Err(ShaderError::UnsupportedFeature {
                offset: word.offset,
                detail: "absolute indirect branch JMX not supported without program base",
            }),
            MaxwellOpcode::Brk
            | MaxwellOpcode::Sync
            | MaxwellOpcode::Cont
            | MaxwellOpcode::Ret
            | MaxwellOpcode::Longjmp => {
                self.step_conv_pop(idx, word, opcode, pred, stack, control_insns)
            }
            MaxwellOpcode::Exit => self.step_exit_insn(idx, word, pred, stack, control_insns),
            MaxwellOpcode::Kil => {
                if self.stage != ShaderStage::Fragment {
                    return Err(ShaderError::UnsupportedFeature {
                        offset: word.offset,
                        detail: "KIL outside fragment stage",
                    });
                }
                if !check_flow_test(word.raw, word.offset, "KIL non-T/F flow_test not supported")? {
                    *control_insns = control_insns.saturating_add(1);
                    return Ok(None);
                }
                if pred.with_flow_test(word.raw).is_always_true()
                    && !self.demote_to_helper_invocation
                {
                    *control_insns = control_insns.saturating_add(1);
                    Ok(Some(CfgTerm::Kill))
                } else {
                    body_words.push(word);
                    Ok(None)
                }
            }
            _ => {
                body_words.push(word);
                Ok(None)
            }
        }
    }

    fn step_cal_insn(
        &mut self,
        idx: usize,
        word: DecodedWord,
        opcode: MaxwellOpcode,
        pred: MaxwellPredicate,
        stack: &[ConvToken],
        control_insns: &mut u32,
    ) -> Result<Option<CfgTerm>, ShaderError> {
        let next_idx = idx.saturating_add(1);
        *control_insns = control_insns.saturating_add(1);
        let target_idx = if opcode == MaxwellOpcode::Jcal {
            compute_abs_branch_target(word, self.offset_to_idx)?
        } else {
            compute_branch_target(word, self.offset_to_idx)?
        };
        if stack.len() >= MAX_CONV_STACK_DEPTH {
            return Err(ShaderError::UnsupportedFeature {
                offset: word.offset,
                detail: "convergence stack depth exceeded",
            });
        }
        let mut cal_stack = stack.to_vec();
        cal_stack.push(ConvToken {
            kind: ConvTokenKind::Pret,
            target_idx: next_idx,
        });
        let true_pc = self.intern_block((target_idx, cal_stack), word.offset)?;
        if pred.is_always_true() {
            Ok(Some(CfgTerm::Jump(true_pc)))
        } else {
            let false_pc =
                self.intern_fallthrough_or_exit(next_idx, stack.to_vec(), word.offset)?;
            Ok(Some(CfgTerm::Branch {
                pred,
                true_pc,
                false_pc,
            }))
        }
    }

    fn step_exit_insn(
        &mut self,
        idx: usize,
        word: DecodedWord,
        pred: MaxwellPredicate,
        stack: &[ConvToken],
        control_insns: &mut u32,
    ) -> Result<Option<CfgTerm>, ShaderError> {
        let next_idx = idx.saturating_add(1);
        *control_insns = control_insns.saturating_add(1);
        if !check_flow_test(
            word.raw,
            word.offset,
            "EXIT non-T/F flow_test not supported",
        )? {
            return Ok(None);
        }
        let pred = pred.with_flow_test(word.raw);
        if let Some(pos) = stack.iter().rposition(|t| t.kind == ConvTokenKind::Pexit)
            && let Some(tok) = stack.get(pos).copied()
        {
            let mut popped_stack = stack.to_vec();
            popped_stack.truncate(pos);
            let true_pc = self.intern_block((tok.target_idx, popped_stack), word.offset)?;
            if pred.is_always_true() {
                Ok(Some(CfgTerm::Jump(true_pc)))
            } else {
                let false_pc =
                    self.intern_fallthrough_or_exit(next_idx, stack.to_vec(), word.offset)?;
                Ok(Some(CfgTerm::Branch {
                    pred,
                    true_pc,
                    false_pc,
                }))
            }
        } else if pred.is_always_true() {
            Ok(Some(CfgTerm::Exit))
        } else {
            let fall_pc = self.intern_fallthrough_or_exit(next_idx, stack.to_vec(), word.offset)?;
            Ok(Some(CfgTerm::CondExit { pred, fall_pc }))
        }
    }

    fn step_conv_pop(
        &mut self,
        idx: usize,
        word: DecodedWord,
        opcode: MaxwellOpcode,
        pred: MaxwellPredicate,
        stack: &[ConvToken],
        control_insns: &mut u32,
    ) -> Result<Option<CfgTerm>, ShaderError> {
        if (word.raw & 0x20) != 0 {
            return Err(ShaderError::UnsupportedFeature {
                offset: word.offset,
                detail: "indirect cbuf BRK/SYNC/CONT not supported",
            });
        }
        *control_insns = control_insns.saturating_add(1);
        if !check_flow_test(
            word.raw,
            word.offset,
            "BRK/SYNC/CONT non-T/F flow_test not supported",
        )? {
            return Ok(None);
        }
        let pred = pred.with_flow_test(word.raw);
        let expected = match opcode {
            MaxwellOpcode::Brk => ConvTokenKind::Pbk,
            MaxwellOpcode::Sync => ConvTokenKind::Ssy,
            MaxwellOpcode::Cont => ConvTokenKind::Pcnt,
            MaxwellOpcode::Longjmp => ConvTokenKind::Plongjmp,
            _ => ConvTokenKind::Pret,
        };
        let pos = stack.iter().rposition(|t| t.kind == expected).ok_or(
            ShaderError::UnsupportedFeature {
                offset: word.offset,
                detail: "BRK/SYNC/CONT without matching PBK/SSY/PCNT",
            },
        )?;
        let target_idx =
            stack
                .get(pos)
                .map(|t| t.target_idx)
                .ok_or(ShaderError::UnsupportedFeature {
                    offset: word.offset,
                    detail: "BRK/SYNC/CONT without matching PBK/SSY/PCNT",
                })?;
        let popped_stack = stack.get(..pos).unwrap_or_default().to_vec();
        let true_pc = self.intern_block((target_idx, popped_stack), word.offset)?;
        if pred.is_always_true() {
            Ok(Some(CfgTerm::Jump(true_pc)))
        } else {
            let next_idx = idx.saturating_add(1);
            let false_pc =
                self.intern_fallthrough_or_exit(next_idx, stack.to_vec(), word.offset)?;
            Ok(Some(CfgTerm::Branch {
                pred,
                true_pc,
                false_pc,
            }))
        }
    }
}

/// Lowers `words` with arbitrary structured/looping/convergence Maxwell control flow into a
/// SPIR-V 1.3 PC-dispatch loop backed by function-scope [`LocalVar`]s.
pub(super) fn lower_maxwell_general_cfg(
    header: &MaxwellHeader,
    words: &[DecodedWord],
    jump_tables: &[u32],
    config: &TranslateConfig,
    geometry_info: Option<crate::ir::GeometryInfo>,
    hw_fp32_ftz: bool,
) -> Result<MaxwellLowerOutput, ShaderError> {
    let offset_to_idx: BTreeMap<u32, usize> = words
        .iter()
        .enumerate()
        .map(|(i, w)| (w.offset, i))
        .collect();
    let indirect = indirect_branches(words, jump_tables, &offset_to_idx)?;
    let mut leaders = collect_leaders(words, &offset_to_idx);
    leaders.extend(
        indirect
            .values()
            .flat_map(|branch| branch.targets.iter().map(|&(_, idx)| idx)),
    );
    let discoverer = CfgDiscoverer {
        stage: header.stage,
        demote_to_helper_invocation: config.demote_to_helper_invocation,
        words,
        offset_to_idx: &offset_to_idx,
        leaders: &leaders,
        indirect: &indirect,
        policy: config.unknown_opcode_policy,
        budget: IrPassBudget::new(config.ir_visit_budget),
        key_to_pc: BTreeMap::new(),
        queue: VecDeque::new(),
        blocks: Vec::new(),
    };
    let cfg_blocks = discoverer.discover_all()?;
    let shape: Vec<CfgShapeTerm> = cfg_blocks
        .iter()
        .map(|blk| match blk.term {
            CfgTerm::Jump(t) => CfgShapeTerm::Jump(t),
            CfgTerm::Branch {
                true_pc, false_pc, ..
            } => CfgShapeTerm::Branch { true_pc, false_pc },
            CfgTerm::Exit => CfgShapeTerm::Exit,
            CfgTerm::Kill => CfgShapeTerm::Kill,
            CfgTerm::CondExit { fall_pc, .. } => CfgShapeTerm::CondExit { fall_pc },
            CfgTerm::Indirect { .. } => {
                let targets = blk.successors();
                CfgShapeTerm::Indirect(targets.into_iter().map(|pc| (pc, pc)).collect())
            }
        })
        .collect();
    let structured = try_structurize(shape);

    let first = lower_cfg_with_mode(
        header,
        &cfg_blocks,
        structured.as_deref(),
        config,
        geometry_info,
        hw_fp32_ftz,
        Pass::Plain,
    );
    match first {
        Ok((out, _)) => return Ok(out),
        Err((err, false)) => return Err(err),
        Err((_, true)) => {}
    }
    // Some pointer or handle comes from another block: learn where registers come from, then retry.
    let flows = match lower_cfg_with_mode(
        header,
        &cfg_blocks,
        structured.as_deref(),
        config,
        geometry_info,
        hw_fp32_ftz,
        Pass::Probe,
    ) {
        Ok((_, flows)) => flows,
        // Something else in the program is not supported either: that is what to report.
        Err((other, _)) => return Err(other),
    };
    let origins = reg_origin::solve(&flows);
    lower_cfg_with_mode(
        header,
        &cfg_blocks,
        structured.as_deref(),
        config,
        geometry_info,
        hw_fp32_ftz,
        Pass::WithOrigins(&origins),
    )
    .map(|(out, _)| out)
    .map_err(|(err, _)| err)
}

fn lower_cfg_with_mode(
    header: &MaxwellHeader,
    cfg_blocks: &[CfgBlock],
    structured: Option<&[StructuredNode]>,
    config: &TranslateConfig,
    geometry_info: Option<crate::ir::GeometryInfo>,
    hw_fp32_ftz: bool,
    pass: Pass<'_>,
) -> Result<(MaxwellLowerOutput, Vec<BlockFlow>), (ShaderError, bool)> {
    if let Some(ast) = structured {
        emit_structured_maxwell_cfg(
            header,
            cfg_blocks,
            ast,
            config,
            geometry_info,
            hw_fp32_ftz,
            pass,
        )
    } else {
        lower_cfg_blocks(header, cfg_blocks, config, geometry_info, hw_fp32_ftz, pass)
    }
}

struct MaxwellStructEmitter<'a> {
    cfg_blocks: &'a [CfgBlock],
    pass: Pass<'a>,
    empty_targets: BTreeMap<u32, BlockId>,
    flows: Vec<BlockFlow>,
    decoded_count: u32,
    unknown_mitigated: u32,
    /// The variable of each [`RouteVar`], once something uses it.
    routes: [Option<LocalId>; 2],
}

impl MaxwellStructEmitter<'_> {
    fn route_local(&mut self, ctx: &mut LowerCtx<'_>, var: RouteVar) -> LocalId {
        let [exit, entry] = &mut self.routes;
        let slot = match var {
            RouteVar::Exit => exit,
            RouteVar::Entry => entry,
        };
        *slot.get_or_insert_with(|| ctx.new_local(IrType::U32))
    }

    fn lower_block_body(
        &mut self,
        ctx: &mut LowerCtx<'_>,
        pc: usize,
    ) -> Result<(), (ShaderError, bool)> {
        let Some(blk) = self.cfg_blocks.get(pc) else {
            return Ok(());
        };
        self.unknown_mitigated = self.unknown_mitigated.saturating_add(blk.unknown_mitigated);
        self.decoded_count = self.decoded_count.saturating_add(blk.control_insns);
        ctx.reset_block_cache();
        if let Pass::WithOrigins(origins) = self.pass {
            ctx.entry_origins = origins.get(pc).cloned().unwrap_or_default();
        }
        for &word in &blk.body_words {
            let insn = decode_instruction(word.offset, word.raw).map_err(|err| (err, false))?;
            self.decoded_count = self.decoded_count.saturating_add(1);
            let guard = ctx.guard_value(insn.pred);
            ctx.dispatch_insn(word, insn.opcode, guard, &self.empty_targets)
                .map_err(|err| (err, ctx.origin_missing))?;
        }
        if matches!(self.pass, Pass::Probe)
            && let Some(slot) = self.flows.get_mut(pc)
        {
            *slot = BlockFlow {
                exits: ctx.exit_origins(),
                successors: blk.successors(),
            };
        }
        Ok(())
    }

    /// Emits both arms of a condition and continues in their merge block. Returns
    /// `(fell_through, broke_loop)`.
    fn emit_if(
        &mut self,
        ctx: &mut LowerCtx<'_>,
        cond: ValueId,
        then_body: &[StructuredNode],
        else_body: &[StructuredNode],
        loop_targets: Option<(BlockId, BlockId)>,
    ) -> Result<(bool, bool), (ShaderError, bool)> {
        let mut broke_loop = false;
        if then_body.is_empty() && else_body.is_empty() {
            return Ok((true, false));
        }
        let merge_blk = ctx.reserve_block_id();
        if else_body.is_empty() {
            let then_blk = ctx.new_block();
            ctx.emit(
                None,
                Inst::CondBranch {
                    cond,
                    true_block: then_blk,
                    false_block: merge_blk,
                    merge_block: merge_blk,
                },
            );
            ctx.set_cur_block(then_blk);
            let (_, t_brk) = self.emit_stmts(ctx, then_body, Some(merge_blk), loop_targets)?;
            broke_loop |= t_brk;
            ctx.push_block(merge_blk);
            ctx.set_cur_block(merge_blk);
        } else if then_body.is_empty() {
            let else_blk = ctx.new_block();
            ctx.emit(
                None,
                Inst::CondBranch {
                    cond,
                    true_block: merge_blk,
                    false_block: else_blk,
                    merge_block: merge_blk,
                },
            );
            ctx.set_cur_block(else_blk);
            let (_, e_brk) = self.emit_stmts(ctx, else_body, Some(merge_blk), loop_targets)?;
            broke_loop |= e_brk;
            ctx.push_block(merge_blk);
            ctx.set_cur_block(merge_blk);
        } else {
            let then_blk = ctx.new_block();
            let else_blk = ctx.reserve_block_id();
            ctx.emit(
                None,
                Inst::CondBranch {
                    cond,
                    true_block: then_blk,
                    false_block: else_blk,
                    merge_block: merge_blk,
                },
            );
            ctx.set_cur_block(then_blk);
            let (t_ft, t_brk) = self.emit_stmts(ctx, then_body, Some(merge_blk), loop_targets)?;
            ctx.push_block(else_blk);
            ctx.set_cur_block(else_blk);
            let (e_ft, e_brk) = self.emit_stmts(ctx, else_body, Some(merge_blk), loop_targets)?;
            broke_loop |= t_brk || e_brk;
            ctx.push_block(merge_blk);
            ctx.set_cur_block(merge_blk);
            if !t_ft && !e_ft {
                ctx.emit(None, Inst::Unreachable);
                return Ok((false, broke_loop));
            }
        }
        Ok((true, broke_loop))
    }

    /// Emits `stmts` starting in `ctx.cur_block()`. Returns `(fell_through, broke_loop)`.
    #[expect(
        clippy::too_many_lines,
        reason = "one arm per structured statement kind"
    )]
    fn emit_stmts(
        &mut self,
        ctx: &mut LowerCtx<'_>,
        stmts: &[StructuredNode],
        fallthrough: Option<BlockId>,
        loop_targets: Option<(BlockId, BlockId)>,
    ) -> Result<(bool, bool), (ShaderError, bool)> {
        let mut broke_loop = false;
        let mut fell_through = true;

        for stmt in stmts {
            if !fell_through {
                break;
            }
            match stmt {
                StructuredNode::Block(pc) => {
                    self.lower_block_body(ctx, *pc)?;
                    ctx.flush_dirty_locals();
                }
                StructuredNode::ExitBlock(pc) => {
                    self.lower_block_body(ctx, *pc)?;
                    ctx.flush_dirty_locals();
                    ctx.emit_fragment_outputs();
                    ctx.emit(None, Inst::Return);
                    fell_through = false;
                }
                StructuredNode::KillBlock(pc) => {
                    self.lower_block_body(ctx, *pc)?;
                    ctx.flush_dirty_locals();
                    ctx.emit(None, Inst::Discard);
                    fell_through = false;
                }
                StructuredNode::CondExitBlock(pc) => {
                    let Some(CfgTerm::CondExit { pred, .. }) =
                        self.cfg_blocks.get(*pc).map(|b| b.term)
                    else {
                        ctx.emit(None, Inst::Unreachable);
                        fell_through = false;
                        continue;
                    };
                    self.lower_block_body(ctx, *pc)?;
                    let cond = ctx.read_condition(pred);
                    ctx.flush_dirty_locals();
                    let exit_blk = ctx.new_block();
                    let merge_blk = ctx.reserve_block_id();
                    ctx.emit(
                        None,
                        Inst::CondBranch {
                            cond,
                            true_block: exit_blk,
                            false_block: merge_blk,
                            merge_block: merge_blk,
                        },
                    );
                    ctx.set_cur_block(exit_blk);
                    ctx.reset_block_cache();
                    ctx.emit_fragment_outputs();
                    ctx.emit(None, Inst::Return);
                    ctx.push_block(merge_blk);
                    ctx.set_cur_block(merge_blk);
                }
                StructuredNode::CondKillBlock(_) => {
                    ctx.emit(None, Inst::Unreachable);
                    fell_through = false;
                }
                StructuredNode::Continue => {
                    if let Some((cont_blk, _)) = loop_targets {
                        ctx.emit(None, Inst::Branch(cont_blk));
                    } else {
                        ctx.emit(None, Inst::Unreachable);
                    }
                    fell_through = false;
                }
                StructuredNode::Break => {
                    if let Some((_, break_blk)) = loop_targets {
                        ctx.emit(None, Inst::Branch(break_blk));
                        broke_loop = true;
                    } else {
                        ctx.emit(None, Inst::Unreachable);
                    }
                    fell_through = false;
                }
                StructuredNode::If {
                    pc,
                    then_body,
                    else_body,
                } => {
                    let Some(CfgTerm::Branch { pred, .. }) =
                        self.cfg_blocks.get(*pc).map(|b| b.term)
                    else {
                        ctx.emit(None, Inst::Unreachable);
                        fell_through = false;
                        continue;
                    };
                    self.lower_block_body(ctx, *pc)?;
                    let cond = ctx.read_condition(pred);
                    ctx.flush_dirty_locals();

                    let (fell, broke) =
                        self.emit_if(ctx, cond, then_body, else_body, loop_targets)?;
                    broke_loop |= broke;
                    fell_through = fell;
                }
                StructuredNode::IfRoute {
                    var,
                    route,
                    then_body,
                    else_body,
                } => {
                    let local = self.route_local(ctx, *var);
                    let lhs = ctx.emit(Some(IrType::U32), Inst::LoadLocal(local));
                    let rhs = ctx.const_u32(*route);
                    let cond = ctx.emit(
                        Some(IrType::U1),
                        Inst::CmpU32 {
                            op: CmpOp::Eq,
                            signed: false,
                            lhs,
                            rhs,
                        },
                    );
                    let (fell, broke) =
                        self.emit_if(ctx, cond, then_body, else_body, loop_targets)?;
                    broke_loop |= broke;
                    fell_through = fell;
                }
                StructuredNode::SetRoute(var, route) => {
                    let local = self.route_local(ctx, *var);
                    let value = ctx.const_u32(*route);
                    ctx.emit(None, Inst::StoreLocal { local, value });
                }
                StructuredNode::IndirectBlock(pc) => {
                    let Some(block) = self.cfg_blocks.get(*pc) else {
                        ctx.emit(None, Inst::Unreachable);
                        fell_through = false;
                        continue;
                    };
                    self.lower_block_body(ctx, *pc)?;
                    let value = emit_indirect_target(ctx, block, NO_ROUTE);
                    let local = self.route_local(ctx, RouteVar::Exit);
                    ctx.emit(None, Inst::StoreLocal { local, value });
                }
                StructuredNode::Leave => {
                    ctx.emit(None, Inst::Return);
                    fell_through = false;
                }
                StructuredNode::Loop { body } => {
                    let loop_header = ctx.reserve_block_id();
                    let loop_body = ctx.reserve_block_id();
                    let loop_continue = ctx.reserve_block_id();
                    let loop_merge = ctx.reserve_block_id();

                    ctx.emit(None, Inst::Branch(loop_header));

                    ctx.push_block(loop_header);
                    ctx.set_cur_block(loop_header);
                    ctx.emit(
                        None,
                        Inst::LoopBranch {
                            body_block: loop_body,
                            merge_block: loop_merge,
                            continue_block: loop_continue,
                        },
                    );

                    ctx.push_block(loop_body);
                    ctx.set_cur_block(loop_body);
                    let (_, inner_broke) = self.emit_stmts(
                        ctx,
                        body,
                        Some(loop_continue),
                        Some((loop_continue, loop_merge)),
                    )?;

                    ctx.push_block(loop_continue);
                    ctx.set_cur_block(loop_continue);
                    ctx.emit(None, Inst::Branch(loop_header));

                    ctx.push_block(loop_merge);
                    ctx.set_cur_block(loop_merge);
                    if !inner_broke {
                        ctx.emit(None, Inst::Unreachable);
                        fell_through = false;
                    }
                }
            }
        }

        if fell_through {
            if let Some(ft) = fallthrough {
                ctx.emit(None, Inst::Branch(ft));
            } else {
                ctx.reset_block_cache();
                ctx.emit_fragment_outputs();
                ctx.emit(None, Inst::Return);
            }
        }

        Ok((fell_through, broke_loop))
    }
}

/// Emits native structured SPIR-V (`OpSelectionMerge`/`OpLoopMerge`) for a reducible Maxwell CFG.
fn emit_structured_maxwell_cfg(
    header: &MaxwellHeader,
    cfg_blocks: &[CfgBlock],
    ast: &[StructuredNode],
    config: &TranslateConfig,
    geometry_info: Option<crate::ir::GeometryInfo>,
    hw_fp32_ftz: bool,
    pass: Pass<'_>,
) -> Result<(MaxwellLowerOutput, Vec<BlockFlow>), (ShaderError, bool)> {
    let mut ctx = LowerCtx::new_for_cfg(header, config.ir_visit_budget, config.device_caps);
    ctx.user_clip_enable = config.user_clip_enable;
    ctx.y_negate = config.y_negate;
    ctx.demote_to_helper_invocation = config.demote_to_helper_invocation;
    ctx.hw_fp32_ftz = hw_fp32_ftz;
    ctx.program.fp32_denorm_flush = hw_fp32_ftz;
    ctx.program.geometry = geometry_info;
    ctx.probing_origins = matches!(pass, Pass::Probe);
    ctx.origins_final = matches!(pass, Pass::WithOrigins(_));
    ctx.open_passthrough(config.geometry_passthrough);

    let entry_block = ctx.cur_block();
    let body_start = ctx.reserve_block_id();
    ctx.push_block(body_start);
    ctx.set_cur_block(body_start);

    let mut emitter = MaxwellStructEmitter {
        cfg_blocks,
        pass,
        empty_targets: BTreeMap::new(),
        flows: if matches!(pass, Pass::Probe) {
            (0..cfg_blocks.len())
                .map(|_| BlockFlow::default())
                .collect()
        } else {
            Vec::new()
        },
        decoded_count: 0,
        unknown_mitigated: 0,
        routes: [None; 2],
    };
    let _ = emitter.emit_stmts(&mut ctx, ast, None, None)?;
    ctx.copy_vertices_on_exits(body_start)
        .map_err(|err| (err, false))?;

    ctx.set_cur_block(entry_block);
    ctx.init_cfg_entry_locals(None, body_start);

    let bindless_trace_visits = ctx.bindless_trace_visits();
    let out = MaxwellLowerOutput {
        program: ctx.into_program(),
        instructions_decoded: emitter.decoded_count,
        unknown_opcodes_mitigated: emitter.unknown_mitigated,
        bindless_trace_visits,
    };
    Ok((out, emitter.flows))
}

/// How [`lower_cfg_blocks`] treats a pointer whose origin is outside its block.
#[derive(Clone, Copy)]
enum Pass<'a> {
    Plain,
    Probe,
    WithOrigins(&'a [EntryOrigins]),
}

impl CfgBlock {
    fn successors(&self) -> Vec<u32> {
        match self.term {
            CfgTerm::Jump(pc) | CfgTerm::CondExit { fall_pc: pc, .. } => vec![pc],
            CfgTerm::Branch {
                true_pc, false_pc, ..
            } => vec![true_pc, false_pc],
            CfgTerm::Indirect { .. } => self.indirect.iter().map(|&(_, pc)| pc).collect(),
            CfgTerm::Exit | CfgTerm::Kill => Vec::new(),
        }
    }
}

/// Emits the dispatch loop for `cfg_blocks`. An error carries whether an origin was missing.
fn lower_cfg_blocks(
    header: &MaxwellHeader,
    cfg_blocks: &[CfgBlock],
    config: &TranslateConfig,
    geometry_info: Option<crate::ir::GeometryInfo>,
    hw_fp32_ftz: bool,
    pass: Pass<'_>,
) -> Result<(MaxwellLowerOutput, Vec<BlockFlow>), (ShaderError, bool)> {
    let mut ctx = LowerCtx::new_for_cfg(header, config.ir_visit_budget, config.device_caps);
    ctx.user_clip_enable = config.user_clip_enable;
    ctx.y_negate = config.y_negate;
    ctx.demote_to_helper_invocation = config.demote_to_helper_invocation;
    ctx.hw_fp32_ftz = hw_fp32_ftz;
    ctx.program.fp32_denorm_flush = hw_fp32_ftz;
    ctx.program.geometry = geometry_info;
    ctx.probing_origins = matches!(pass, Pass::Probe);
    ctx.origins_final = matches!(pass, Pass::WithOrigins(_));
    ctx.open_passthrough(config.geometry_passthrough);
    let entry_block = ctx.cur_block();
    let pc_local = ctx.new_local(IrType::U32);

    let loop_header = ctx.new_block();
    let switch_header = ctx.new_block();
    let default_block = ctx.new_block();
    let switch_merge = ctx.reserve_block_id();
    let loop_continue = ctx.reserve_block_id();
    let loop_merge = ctx.reserve_block_id();

    let mut switch_targets: Vec<(u32, BlockId)> = Vec::with_capacity(cfg_blocks.len());
    let mut bb_ids: Vec<BlockId> = Vec::with_capacity(cfg_blocks.len());
    for i in 0..cfg_blocks.len() {
        let bb = ctx.reserve_block_id();
        bb_ids.push(bb);
        switch_targets.push((u32::try_from(i).unwrap_or(0), bb));
    }

    // loop_header: if pc != u32::MAX -> switch_header else loop_merge.
    ctx.set_cur_block(loop_header);
    let pc_val = ctx.emit(Some(IrType::U32), Inst::LoadLocal(pc_local));
    let sentinel = ctx.const_u32(u32::MAX);
    let keep_going = ctx.emit(
        Some(IrType::U1),
        Inst::CmpU32 {
            op: CmpOp::Ne,
            signed: false,
            lhs: pc_val,
            rhs: sentinel,
        },
    );
    ctx.emit(
        None,
        Inst::LoopCondBranch {
            cond: keep_going,
            body_block: switch_header,
            merge_block: loop_merge,
            continue_block: loop_continue,
        },
    );

    // switch_header: dispatch pc to bb_0..bb_{N-1} or default_block.
    ctx.set_cur_block(switch_header);
    ctx.emit(
        None,
        Inst::Switch {
            selector: pc_val,
            default_block,
            merge_block: switch_merge,
            targets: switch_targets,
        },
    );

    // default_block: terminate loop cleanly.
    ctx.set_cur_block(default_block);
    let def_done = ctx.const_u32(u32::MAX);
    ctx.emit(
        None,
        Inst::StoreLocal {
            local: pc_local,
            value: def_done,
        },
    );
    ctx.emit(None, Inst::Branch(switch_merge));

    let empty_targets = BTreeMap::new();
    let mut decoded_count = 0u32;
    let mut unknown_mitigated = 0u32;

    let mut flows = Vec::new();
    for (idx, (blk, &bb_id)) in cfg_blocks.iter().zip(bb_ids.iter()).enumerate() {
        unknown_mitigated = unknown_mitigated.saturating_add(blk.unknown_mitigated);
        decoded_count = decoded_count.saturating_add(blk.control_insns);
        ctx.push_block(bb_id);
        ctx.set_cur_block(bb_id);
        ctx.reset_block_cache();
        if let Pass::WithOrigins(origins) = pass {
            ctx.entry_origins = origins.get(idx).cloned().unwrap_or_default();
        }

        for &word in &blk.body_words {
            let insn = decode_instruction(word.offset, word.raw).map_err(|err| (err, false))?;
            decoded_count = decoded_count.saturating_add(1);
            let guard = ctx.guard_value(insn.pred);
            ctx.dispatch_insn(word, insn.opcode, guard, &empty_targets)
                .map_err(|err| (err, ctx.origin_missing))?;
        }
        if matches!(pass, Pass::Probe) {
            flows.push(BlockFlow {
                exits: ctx.exit_origins(),
                successors: blk.successors(),
            });
        }

        emit_cfg_terminator(&mut ctx, blk, pc_local, switch_merge);
    }

    ctx.push_block(switch_merge);
    ctx.set_cur_block(switch_merge);
    ctx.emit(None, Inst::Branch(loop_continue));

    ctx.push_block(loop_continue);
    ctx.set_cur_block(loop_continue);
    ctx.emit(None, Inst::Branch(loop_header));

    ctx.push_block(loop_merge);
    ctx.set_cur_block(loop_merge);
    ctx.emit(None, Inst::Return);
    ctx.copy_vertices_on_exits(loop_header)
        .map_err(|err| (err, false))?;

    // Populate entry_block (blocks[0]) last so only touched registers/predicates are initialized.
    ctx.set_cur_block(entry_block);
    ctx.init_cfg_entry_locals(Some(pc_local), loop_header);

    let bindless_trace_visits = ctx.bindless_trace_visits();
    let out = MaxwellLowerOutput {
        program: ctx.into_program(),
        instructions_decoded: decoded_count,
        unknown_opcodes_mitigated: unknown_mitigated,
        bindless_trace_visits,
    };
    Ok((out, flows))
}

/// Flushes `block` and finds the block that its jump table leads to, or `none` when the table has
/// no entry for the value: the index is clamped to the table, so that means corrupt guest data.
fn emit_indirect_target(ctx: &mut LowerCtx<'_>, block: &CfgBlock, none: u32) -> ValueId {
    let value = match block.term {
        CfgTerm::Indirect { register } => ctx.read_u32(register),
        _ => ctx.const_u32(none),
    };
    ctx.flush_dirty_locals();
    let mut next_pc = ctx.const_u32(none);
    for &(entry, pc) in &block.indirect {
        let entry_val = ctx.const_u32(entry);
        let pc_val = ctx.const_u32(pc);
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
    ctx: &mut LowerCtx<'_>,
    block: &CfgBlock,
    pc_local: LocalId,
    switch_merge: BlockId,
) {
    match block.term {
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
        CfgTerm::Kill => {
            ctx.emit(None, Inst::Discard);
        }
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
            pred,
            true_pc,
            false_pc,
        } => {
            let cond = ctx.read_condition(pred);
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
        CfgTerm::CondExit { pred: p, fall_pc } => {
            let cond = ctx.read_condition(p);
            ctx.flush_dirty_locals();
            let exit_blk = ctx.new_block();
            let fall_blk = ctx.new_block();
            let join_blk = ctx.reserve_block_id();
            ctx.emit(
                None,
                Inst::CondBranch {
                    cond,
                    true_block: exit_blk,
                    false_block: fall_blk,
                    merge_block: join_blk,
                },
            );

            ctx.set_cur_block(exit_blk);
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

            ctx.set_cur_block(fall_blk);
            let fall_val = ctx.const_u32(fall_pc);
            ctx.emit(
                None,
                Inst::StoreLocal {
                    local: pc_local,
                    value: fall_val,
                },
            );
            ctx.emit(None, Inst::Branch(join_blk));

            ctx.push_block(join_blk);
            ctx.set_cur_block(join_blk);
            ctx.emit(None, Inst::Branch(switch_merge));
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::contract::{ShaderError, ShaderUnknownOpcodePolicy, TranslateConfig};
    use crate::frontend::maxwell::{lower_maxwell, pack_bundles};
    use crate::header::MaxwellHeader;
    use crate::ir::Inst;

    const PT: u64 = 7 << 16;

    fn pred(word: u64, idx: u8, neg: bool) -> u64 {
        let f = u64::from(idx & 7) | (u64::from(neg) << 3);
        (word & !(0x0Fu64 << 16)) | (f << 16)
    }

    fn enc_rel(op12: u64, rel_bytes: i32, p_idx: u8, neg: bool) -> u64 {
        let off24 = u64::from(rel_bytes.cast_unsigned() & 0x00FF_FFFF);
        pred((op12 << 48) | (off24 << 20) | 0x0F, p_idx, neg)
    }

    fn enc_bra(rel: i32, p: u8, neg: bool) -> u64 {
        enc_rel(0xE240, rel, p, neg)
    }

    fn enc_pbk(rel: i32) -> u64 {
        enc_rel(0xE2A0, rel, 0, false)
    }

    fn enc_ssy(rel: i32) -> u64 {
        enc_rel(0xE290, rel, 0, false)
    }

    fn enc_pcnt(rel: i32) -> u64 {
        enc_rel(0xE2B0, rel, 0, false)
    }

    fn enc_brk(p: u8, neg: bool) -> u64 {
        pred((0xE340u64 << 48) | 0x0F, p, neg)
    }

    fn enc_cont(p: u8, neg: bool) -> u64 {
        pred((0xE350u64 << 48) | 0x0F, p, neg)
    }

    fn enc_sync(p: u8, neg: bool) -> u64 {
        pred((0xF0F8u64 << 48) | 0x0F, p, neg)
    }

    fn enc_exit(p: u8, neg: bool) -> u64 {
        pred((0xE300u64 << 48) | 0x0F, p, neg)
    }

    fn enc_kil(p: u8, neg: bool) -> u64 {
        pred((0xE330u64 << 48) | 0x0F, p, neg)
    }

    fn enc_mov32i(dst: u8, imm: u32) -> u64 {
        (0x0100u64 << 48) | (u64::from(imm) << 20) | PT | (0x0Fu64 << 12) | u64::from(dst)
    }

    fn enc_nop() -> u64 {
        (0x50B0u64 << 48) | PT
    }

    fn fs_hdr() -> MaxwellHeader {
        MaxwellHeader::parse(&MaxwellHeader::synthetic_fragment(&[], 0xF, false)).unwrap()
    }

    #[test]
    fn general_cfg_handles_pbk_ssy_pcnt_loops_sched_align_and_flow_test_f() {
        let hdr = fs_hdr();
        let cfg = TranslateConfig::default();

        // 1. PBK + multi-case switch + BRK -> shared merge -> EXIT.
        // 0x08: PBK -> 0x48 (+56), 0x10: @P0 BRA -> 0x28 (+16), 0x18: MOV32I R0, 1
        // 0x28: BRK, 0x30: MOV32I R0, 2, 0x38: BRK
        // 0x48: EXIT
        let sw = pack_bundles(&[
            enc_pbk(56),           // 0x08 -> 0x48
            enc_bra(16, 0, false), // 0x10 -> 0x28
            enc_mov32i(0, 1),      // 0x18
            enc_brk(7, false),     // 0x28
            enc_mov32i(0, 2),      // 0x30
            enc_brk(7, false),     // 0x38
            enc_exit(7, false),    // 0x48
        ]);
        let r_sw = lower_maxwell(&hdr, &sw, &cfg).unwrap();
        assert_ne!(r_sw.program.locals.len(), 0);
        // Verify flush_dirty_locals stores R0 to a register local inside a structured branch arm.
        assert!(r_sw.program.blocks.iter().skip(1).any(|b| {
            b.insts
                .iter()
                .any(|n| matches!(n.inst, Inst::StoreLocal { .. }))
        }));
        // Reducible diamond compiles to structured CondBranch without a PC-dispatch Switch.
        assert!(r_sw.program.blocks.iter().any(|b| {
            b.insts
                .iter()
                .any(|n| matches!(n.inst, Inst::CondBranch { .. }))
        }));
        assert!(!r_sw.program.blocks.iter().any(|b| {
            b.insts
                .iter()
                .any(|n| matches!(n.inst, Inst::Switch { .. }))
        }));

        // Verify fallthrough into a loop header at idx 2 splits into a structured LoopBranch
        // (kills collect_leaders and build_one_block leader-split mutants).
        // 0x08: MOV32I R0, 1; 0x10: NOP; 0x18: MOV32I R1, 2 (loop header, idx=2);
        // 0x28: @P0 BRA -> 0x18 (-24); 0x30: EXIT.
        let split_loop = pack_bundles(&[
            enc_mov32i(0, 1),
            enc_nop(),
            enc_mov32i(1, 2),
            enc_bra(-24, 0, false),
            enc_exit(7, false),
        ]);
        let r_split = lower_maxwell(&hdr, &split_loop, &cfg).unwrap();
        assert!(r_split.program.blocks.iter().any(|b| {
            b.insts
                .iter()
                .any(|n| matches!(n.inst, Inst::LoopBranch { .. }))
        }));
        assert!(!r_split.program.blocks.iter().any(|b| {
            b.insts
                .iter()
                .any(|n| matches!(n.inst, Inst::Switch { .. }))
        }));

        // 2. SSY + conditional SYNC (fallthrough keeps stack!) + unconditional SYNC.
        // 0x08: SSY -> 0x28 (+24), 0x10: @P0 SYNC, 0x18: SYNC, 0x28: EXIT.
        let ssy_prog = pack_bundles(&[
            enc_ssy(24),
            enc_sync(0, false),
            enc_sync(7, false),
            enc_exit(7, false),
        ]);
        assert!(lower_maxwell(&hdr, &ssy_prog, &cfg).is_ok());

        // 3. PCNT + backward loop BRA + CONT + BRK unwinding inner SSY/PCNT.
        // 0x08: PBK -> 0x48 (+56), 0x10: PCNT -> 0x38 (+32), 0x18: SSY -> 0x38 (+24),
        // 0x28: @P0 BRK (unwinds SSY+PCNT+PBK -> 0x48), 0x30: CONT (unwinds SSY+PCNT -> 0x38),
        // 0x38: BRA -> 0x10 (-48, stack = [PBK]), 0x48: EXIT.
        let loop_prog = pack_bundles(&[
            enc_pbk(56),            // 0x08 -> 0x48
            enc_pcnt(32),           // 0x10 -> 0x38
            enc_ssy(24),            // 0x18 -> 0x38
            enc_brk(0, false),      // 0x28
            enc_cont(7, false),     // 0x30
            enc_bra(-48, 7, false), // 0x38 -> 0x10
            enc_exit(7, false),     // 0x48
        ]);
        assert!(lower_maxwell(&hdr, &loop_prog, &cfg).is_ok());

        // 4. Branch target landing on % 32 == 0 scheduling boundary (0x20 -> aligned to 0x28).
        // 0x08: BRA +16 -> 0x20 (aligned to 0x28), 0x10: NOP, 0x18: NOP, 0x28: EXIT.
        let sched_align = pack_bundles(&[
            enc_bra(16, 7, false), // 0x08 + 8 + 16 = 0x20 -> 0x28
            enc_nop(),
            enc_nop(),
            enc_exit(7, false),
        ]);
        let r_align = lower_maxwell(&hdr, &sched_align, &cfg).unwrap();
        assert!(r_align.program.blocks.len() >= 2);

        // 5. flow_test == 0x00 (never taken) on BRA/BRK/EXIT/KIL, @!PT skip on BRA, conditional
        // EXIT & KIL, unconditional KIL, and implicit return at end of stream.
        let bra_never = (0xE240u64 << 48) | PT; // flow_test = 0
        let break_never = (0xE340u64 << 48) | PT;
        let exit_never = (0xE300u64 << 48) | PT;
        let kil_never = (0xE330u64 << 48) | PT;
        let bra_pred_false = pred(enc_bra(0, 7, false), 7, true); // @!PT skipped
        let misc = pack_bundles(&[
            bra_never,
            bra_pred_false,
            break_never,
            exit_never,
            kil_never,
            enc_kil(0, false),
            enc_exit(0, false),
            enc_mov32i(0, 7),
        ]);
        let r_misc = lower_maxwell(&hdr, &misc, &cfg).unwrap();
        // EXIT with flow_test == 0x00 must NOT terminate the block before MOV32I R0, 7.
        assert!(
            r_misc
                .program
                .blocks
                .iter()
                .skip(1)
                .any(|b| { b.insts.iter().any(|n| matches!(n.inst, Inst::ConstU32(7))) })
        );

        // PBK/SSY/PCNT are unpredicated: bits [19:16] == 0x0 AND 0xF both execute unconditionally.
        for pbits in [0x0u64, 0xFu64] {
            for (push_op, pop_insn) in [
                (0xE2A0u64, enc_brk(7, false)),
                (0xE290u64, enc_sync(7, false)),
                (0xE2B0u64, enc_cont(7, false)),
            ] {
                let push = (push_op << 48) | (8u64 << 20) | (pbits << 16);
                let prog = pack_bundles(&[push, pop_insn, enc_exit(7, false)]);
                assert!(
                    lower_maxwell(&hdr, &prog, &cfg).is_ok(),
                    "push_op=0x{push_op:04x} pbits=0x{pbits:x}"
                );
            }
        }

        // Conditional BRA at end of stream (slot 2 of 3-word bundle) interns the canonical fall-off Exit block.
        let end_cond = pack_bundles(&[enc_pbk(0), enc_nop(), enc_bra(-8, 0, false)]);
        let r_end = lower_maxwell(&hdr, &end_cond, &cfg).unwrap();
        assert!(r_end.program.blocks.iter().any(|b| {
            b.insts
                .iter()
                .any(|n| matches!(n.inst, Inst::LoopBranch { .. }))
        }));
        assert!(!r_end.program.blocks.iter().any(|b| {
            b.insts
                .iter()
                .any(|n| matches!(n.inst, Inst::Switch { .. }))
        }));

        let uncond_kil = pack_bundles(&[enc_pbk(8), enc_kil(7, false), enc_exit(7, false)]);
        let r_kil = lower_maxwell(&hdr, &uncond_kil, &cfg).unwrap();
        // Unconditional KIL must be the FINAL instruction (terminator) of its block.
        assert!(
            r_kil
                .program
                .blocks
                .iter()
                .any(|b| { matches!(b.insts.last().map(|n| &n.inst), Some(Inst::Discard)) })
        );

        // 6. Unknown opcode policy inside general CFG: Exact fails, ZeroNop mitigates.
        let unk = 0xFFFF_FFFF_FFFF_FFFFu64;
        let with_unk = pack_bundles(&[enc_pbk(8), unk, enc_exit(7, false)]);
        assert!(matches!(
            lower_maxwell(&hdr, &with_unk, &cfg),
            Err(ShaderError::UnknownOpcode { .. })
        ));
        let cfg_zn = TranslateConfig {
            unknown_opcode_policy: ShaderUnknownOpcodePolicy::ZeroNop,
            ..TranslateConfig::default()
        };
        let r_zn = lower_maxwell(&hdr, &with_unk, &cfg_zn).unwrap();
        assert_eq!(r_zn.unknown_opcodes_mitigated, 1);
    }

    #[test]
    fn general_cfg_fails_closed_on_invalid_convergence_targets_flags_and_limits() {
        let hdr = fs_hdr();
        let vs_hdr = MaxwellHeader::parse(&MaxwellHeader::synthetic_vertex(&[], 0xF, &[])).unwrap();
        let cfg = TranslateConfig::default();

        // Missing PBK / SSY / PCNT on BRK / SYNC / CONT.
        for pop in [enc_brk(7, false), enc_sync(7, false), enc_cont(7, false)] {
            assert!(matches!(
                lower_maxwell(&hdr, &pack_bundles(&[pop, enc_exit(7, false)]), &cfg),
                Err(ShaderError::UnsupportedFeature { .. })
            ));
        }

        // is_cbuf (bit 5) on PBK/SSY/PCNT/BRA/BRK/SYNC/CONT.
        for cbuf_insn in [
            enc_pbk(8) | (1u64 << 5),
            enc_ssy(8) | (1u64 << 5),
            enc_pcnt(8) | (1u64 << 5),
            enc_brk(7, false) | (1u64 << 5),
            enc_sync(7, false) | (1u64 << 5),
            enc_cont(7, false) | (1u64 << 5),
        ] {
            assert!(matches!(
                lower_maxwell(&hdr, &pack_bundles(&[cbuf_insn, enc_exit(7, false)]), &cfg),
                Err(ShaderError::UnsupportedFeature { .. })
            ));
        }
        // BRA with is_cbuf inside general CFG.
        let bra_cbuf_cfg = pack_bundles(&[
            enc_pbk(8),
            enc_bra(0, 7, false) | (1u64 << 5),
            enc_exit(7, false),
        ]);
        assert!(matches!(
            lower_maxwell(&hdr, &bra_cbuf_cfg, &cfg),
            Err(ShaderError::UnsupportedFeature { .. })
        ));

        // Maxwell CC flow_test (e.g. 0x05) on BRA/EXIT/KIL inside general CFG lowers cleanly.
        for cc_ft in [
            (0xE240u64 << 48) | PT | 0x05,
            (0xE300u64 << 48) | PT | 0x05,
            (0xE330u64 << 48) | PT | 0x05,
        ] {
            assert!(
                lower_maxwell(
                    &hdr,
                    &pack_bundles(&[enc_pbk(8), cc_ft, enc_exit(7, false)]),
                    &cfg
                )
                .is_ok()
            );
        }

        // OOB negative, unaligned (% 8 != 0), and unmatched branch target.
        for bad_tgt in [enc_pbk(-64), enc_pbk(4), enc_pbk(512)] {
            assert!(matches!(
                lower_maxwell(&hdr, &pack_bundles(&[bad_tgt, enc_exit(7, false)]), &cfg),
                Err(ShaderError::UnsupportedFeature { .. })
            ));
        }

        // KIL outside Fragment stage in general CFG.
        assert!(matches!(
            lower_maxwell(
                &vs_hdr,
                &pack_bundles(&[enc_pbk(8), enc_kil(7, false), enc_exit(7, false)]),
                &cfg
            ),
            Err(ShaderError::UnsupportedFeature { .. })
        ));

        // Convergence stack depth > 32 fails closed.
        let mut deep = vec![enc_pbk(0); 33];
        deep.push(enc_exit(7, false));
        assert!(matches!(
            lower_maxwell(&hdr, &pack_bundles(&deep), &cfg),
            Err(ShaderError::UnsupportedFeature {
                detail: "convergence stack depth exceeded",
                ..
            })
        ));

        // PassBudgetExceeded when ir_visit_budget is tiny.
        let tight_cfg = TranslateConfig {
            ir_visit_budget: 2,
            ..TranslateConfig::default()
        };
        let loop_code = pack_bundles(&[enc_pbk(8), enc_nop(), enc_nop(), enc_exit(7, false)]);
        assert!(matches!(
            lower_maxwell(&hdr, &loop_code, &tight_cfg),
            Err(ShaderError::PassBudgetExceeded { .. })
        ));

        // PRET (unpredicated, bits [19:16]==0) + BRA subroutine + RET -> EXIT succeeds,
        // while RET without matching PRET fails closed.
        let pret_insn = |rel_bytes: i32| -> u64 {
            let off24 = u64::from(rel_bytes.cast_unsigned() & 0x00FF_FFFF);
            (0xE270u64 << 48) | (off24 << 20)
        };
        let ret_insn = (0xE320u64 << 48) | PT | 0x0F;
        // 0x08: PRET -> 0x18 (rel = +8), 0x10: BRA -> 0x28 (rel = +16), 0x18: EXIT, 0x28: RET
        let pret_ret_code = pack_bundles(&[
            pret_insn(8),          // 0x08 -> 0x18
            enc_bra(16, 7, false), // 0x10 -> 0x28
            enc_exit(7, false),    // 0x18 (return target)
            ret_insn,              // 0x28 (subroutine body)
        ]);
        let pret_out = lower_maxwell(&hdr, &pret_ret_code, &cfg).unwrap();
        assert_ne!(pret_out.program.locals.len(), 0);

        // RET without PRET fails closed.
        assert!(matches!(
            lower_maxwell(&hdr, &pack_bundles(&[ret_insn, enc_exit(7, false)]), &cfg),
            Err(ShaderError::UnsupportedFeature { .. })
        ));
    }

    #[test]
    fn predicated_bra_and_brk_falloff_emit_fragment_outputs() {
        use crate::ir::AttrId;
        let hdr =
            MaxwellHeader::parse(&MaxwellHeader::synthetic_fragment(&[], 0xF, false)).unwrap();
        let cfg = TranslateConfig::default();

        // 1. Fragment shader ending at slot 2 (0x18, index == words.len() - 1) with predicated
        // backward @P0 BRA (0x18 -> 0x08, rel = -24); its false path falls off end (next_idx == words.len())
        // and must still emit ColorTarget(0, 0..4) stores.
        let bra_falloff = pack_bundles(&[
            enc_nop(),              // 0x08 (loop target)
            enc_nop(),              // 0x10
            enc_bra(-24, 0, false), // 0x18 -> 0x08 (last word; false path falls off end)
        ]);
        let bra_out = lower_maxwell(&hdr, &bra_falloff, &cfg).unwrap();
        let bra_color_stores = bra_out
            .program
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .filter(|n| {
                matches!(
                    n.inst,
                    Inst::StoreAttr {
                        attr: AttrId::ColorTarget(0, _),
                        ..
                    }
                )
            })
            .count();
        assert_eq!(bra_color_stores, 4);

        // 2. Fragment shader ending at slot 2 of bundle 1 (0x38, index == words.len() - 1) with
        // predicated @P0 BRK whose false path falls past the last word.
        let break_falloff_code = pack_bundles(&[
            enc_pbk(8),            // 0x08 -> 0x18
            enc_bra(32, 7, false), // 0x10 -> 0x38
            enc_exit(7, false),    // 0x18 (PBK target, emits 4 color stores)
            enc_nop(),             // 0x28
            enc_nop(),             // 0x30
            enc_brk(0, false), // 0x38 (last word: !P0 falls off end -> must also emit 4 color stores!)
        ]);
        let break_out = lower_maxwell(&hdr, &break_falloff_code, &cfg).unwrap();
        let break_color_stores = break_out
            .program
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .filter(|n| {
                matches!(
                    n.inst,
                    Inst::StoreAttr {
                        attr: AttrId::ColorTarget(0, _),
                        ..
                    }
                )
            })
            .count();
        // 4 stores in the EXIT block at 0x18 + 4 stores in the canonical fall-off Exit block.
        assert_eq!(break_color_stores, 8);

        // 3. Fragment shader ending at slot 2 (0x18) with predicated @P0 EXIT inside general CFG:
        // both the taken @P0 path and the !P0 fall-off path must emit 4 ColorTarget(0, 0..4) stores.
        let cond_exit_falloff = pack_bundles(&[
            enc_pbk(0),         // 0x08 (forces general CFG)
            enc_nop(),          // 0x10
            enc_exit(0, false), // 0x18 (last word: !P0 falls off end -> canonical Exit block!)
        ]);
        let ce_out = lower_maxwell(&hdr, &cond_exit_falloff, &cfg).unwrap();
        let ce_color_stores = ce_out
            .program
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .filter(|n| {
                matches!(
                    n.inst,
                    Inst::StoreAttr {
                        attr: AttrId::ColorTarget(0, _),
                        ..
                    }
                )
            })
            .count();
        assert_eq!(ce_color_stores, 8);
    }

    #[test]
    fn cal_unpredicated_zero_flow_test_jumps_and_returns_via_ret() {
        let hdr =
            MaxwellHeader::parse(&MaxwellHeader::synthetic_fragment(&[], 0xF, false)).unwrap();
        let cfg = TranslateConfig::default();
        // CAL with bits[19:16]==0 and bits[4:0]==0: must NOT become a NOP.
        // 0x08: CAL +24 -> 0x28 (schedule word at 0x20)
        // 0x10: EXIT (return target)
        // 0x18: NOP
        // 0x28: MOV32I R0, 0x3F800000
        // 0x30: RET
        let cal_insn = (0xE260u64 << 48) | (24u64 << 20);
        let mov32i_r0 = (0x0100u64 << 48) | (0x3F80_0000u64 << 20) | PT | (0x0Fu64 << 12);
        let ret_insn = (0xE320u64 << 48) | PT | 0x0F;
        let code = pack_bundles(&[
            cal_insn,           // 0x08 -> 0x28
            enc_exit(7, false), // 0x10 (return target)
            enc_exit(7, false), // 0x18 (guards against abs target 24 = 0x18)
            mov32i_r0,          // 0x28 (subroutine sets R0 = 1.0f)
            ret_insn,           // 0x30 (returns to 0x10)
        ]);
        let out = lower_maxwell(&hdr, &code, &cfg).unwrap();
        let has_one_f32 = out
            .program
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .any(|n| matches!(n.inst, Inst::ConstU32(0x3F80_0000)));
        assert!(
            has_one_f32,
            "CAL with bits[19:16]==0 and bits[4:0]==0 must jump to target and return via RET"
        );
    }

    #[test]
    fn needs_general_cfg_respects_demote_and_kil_flow_test() {
        use super::needs_general_cfg;
        let kil_t = (0xE330u64 << 48) | PT | 0x0F;
        let kil_f = (0xE330u64 << 48) | PT;
        let kil_p0 = (0xE330u64 << 48) | 0x0F;
        let words_uncond = crate::frontend::maxwell::decode_bundles(&pack_bundles(&[
            kil_t,
            enc_pbk(0),
            enc_exit(7, false),
        ]))
        .unwrap();
        assert!(!needs_general_cfg(&words_uncond, false));
        assert!(needs_general_cfg(&words_uncond, true));

        let words_cond = crate::frontend::maxwell::decode_bundles(&pack_bundles(&[
            kil_p0,
            enc_pbk(0),
            enc_exit(7, false),
        ]))
        .unwrap();
        assert!(needs_general_cfg(&words_cond, false));

        let words_f = crate::frontend::maxwell::decode_bundles(&pack_bundles(&[
            kil_f,
            enc_pbk(0),
            enc_exit(7, false),
        ]))
        .unwrap();
        assert!(needs_general_cfg(&words_f, false));

        // Straight-line KIL.T followed by BRA with demote=true must keep BRA target reachable.
        let hdr =
            MaxwellHeader::parse(&MaxwellHeader::synthetic_fragment(&[], 0xF, false)).unwrap();
        let demote_cfg = TranslateConfig {
            demote_to_helper_invocation: true,
            device_caps: crate::contract::DeviceCaps {
                supports_demote_to_helper_invocation: true,
                ..crate::contract::DeviceCaps::default()
            },
            ..TranslateConfig::default()
        };
        let bra_after_kil = pack_bundles(&[kil_t, enc_bra(0, 7, false), enc_exit(7, false)]);
        assert!(lower_maxwell(&hdr, &bra_after_kil, &demote_cfg).is_ok());
    }

    #[test]
    fn structured_maxwell_cfg_keeps_bar_sync_in_uniform_control_flow() {
        // Compute shader mirroring Ori's separable blur: divergent pre-barrier branch via SSY/SYNC
        // reconverging before BAR.SYNC, followed by conditional early EXIT and EXIT.
        // 0x08: SSY -> 0x28 (+24)
        // 0x10: @P0 BRA -> 0x28 (+16)
        // 0x18: MOV32I R0, 42
        // 0x28: BAR.SYNC 0  (0xF0A8 << 48 | PT)
        // 0x30: @P1 EXIT
        // 0x38: MOV32I R1, 99
        // 0x48: EXIT
        let mut hdr = fs_hdr();
        hdr.stage = crate::ShaderStage::Compute;
        hdr.ps_omap_target = 0;
        let bar_sync = (0xF0A8u64 << 48) | (0x80u64 << 32) | (1u64 << 43) | (1u64 << 44) | PT;
        let words = pack_bundles(&[
            enc_ssy(24),
            enc_bra(16, 0, false),
            enc_mov32i(0, 42),
            bar_sync,
            enc_exit(1, false),
            enc_mov32i(1, 99),
            enc_exit(7, false),
        ]);
        let cfg = TranslateConfig::default();
        let lowered = lower_maxwell(&hdr, &words, &cfg).unwrap();
        assert!(
            !lowered.program.blocks.iter().any(|b| {
                b.insts
                    .iter()
                    .any(|n| matches!(n.inst, Inst::Switch { .. }))
            }),
            "reducible CFG with BAR.SYNC must not fall back to PC-dispatch Switch"
        );
        // ControlBarrier must sit in the post-selection merge block (uniform control flow).
        let merge_blk = lowered
            .program
            .blocks
            .iter()
            .find_map(|b| {
                b.insts.iter().find_map(|n| match n.inst {
                    Inst::CondBranch { merge_block, .. } => Some(merge_block),
                    _ => None,
                })
            })
            .expect("expected structured CondBranch before BAR.SYNC");
        let bar_in_merge = lowered
            .program
            .blocks
            .iter()
            .find(|b| b.id == merge_blk)
            .is_some_and(|b| {
                b.insts
                    .iter()
                    .any(|n| matches!(n.inst, Inst::ControlBarrier))
            });
        assert!(
            bar_in_merge,
            "BAR.SYNC must execute at the reconverged selection merge block"
        );
    }

    #[test]
    fn irreducible_maxwell_cfg_becomes_a_loop_without_pc_dispatch() {
        // Two-entry irreducible loop:
        // 0x08: @P0 BRA -> 0x28 (+24)   (entry jumps into either A=0x10 or B=0x28)
        // 0x10: MOV32I R0, 1            (A)
        // 0x18: @P1 BRA -> 0x28 (+8)    (A -> B or fallthrough to EXIT at 0x38? no, 0x28 is next)
        // Use explicit non-adjacent blocks:
        // 0x08: @P0 BRA -> 0x28 (+24)   (entry -> B=0x28, fallthrough -> A=0x10)
        // 0x10: MOV32I R0, 1            (A)
        // 0x18: @P1 BRA -> 0x48 (+40)   (A -> EXIT=0x48, fallthrough -> B=0x28)
        // 0x28: MOV32I R0, 2            (B)
        // 0x30: @P2 BRA -> 0x10 (-40)   (B -> A=0x10, fallthrough -> EXIT=0x48)
        // 0x38: NOP
        // 0x48: EXIT
        let hdr = fs_hdr();
        let prog = pack_bundles(&[
            enc_bra(24, 0, false),  // 0x08 -> 0x28
            enc_mov32i(0, 1),       // 0x10
            enc_bra(40, 1, false),  // 0x18 -> 0x48
            enc_mov32i(0, 2),       // 0x28
            enc_bra(-40, 2, false), // 0x30 -> 0x10
            enc_nop(),              // 0x38
            enc_exit(7, false),     // 0x48
        ]);
        let cfg = TranslateConfig::default();
        let lowered = lower_maxwell(&hdr, &prog, &cfg).unwrap();
        let count = |wanted: fn(&Inst) -> bool| {
            let insts = lowered.program.blocks.iter().flat_map(|b| &b.insts);
            insts.filter(|node| wanted(&node.inst)).count()
        };
        assert_eq!(count(|inst| matches!(inst, Inst::Switch { .. })), 0);
        let is_loop =
            |inst: &Inst| matches!(inst, Inst::LoopCondBranch { .. } | Inst::LoopBranch { .. });
        assert!(count(is_loop) > 0);
    }
}
