//! Structured control-flow emitter for reducible Ampere CFGs.
//!
//! Uses the shared [`crate::frontend::structurize`] graph structurizer to emit native SPIR-V 1.3
//! structured constructs (`OpSelectionMerge`, `OpLoopMerge`, direct `break`/`continue`/`return`)
//! instead of a PC-dispatch `while { switch (pc) }` state machine.

use crate::contract::{ShaderError, TranslateConfig};
use crate::frontend::ampere::cfg::{BlockOriginSnapshot, CfgBlock, CfgTerm};
use crate::frontend::ampere::lower::{AmpereLowerCtx, AmpereLowerOutput, BlockOriginSummary};
use crate::frontend::structurize::{CfgShapeTerm, StructuredNode, try_structurize};
use crate::header::MaxwellHeader;
use crate::ir::{BlockId, Inst};

/// Attempts to reconstruct a strictly-nested structured AST from Ampere `cfg_blocks`.
pub(super) fn try_structurize_cfg(cfg_blocks: &[CfgBlock]) -> Option<Vec<StructuredNode>> {
    let terms: Vec<CfgShapeTerm> = cfg_blocks
        .iter()
        .map(|blk| match blk.term {
            CfgTerm::Jump(t) => CfgShapeTerm::Jump(t),
            CfgTerm::Branch {
                true_pc, false_pc, ..
            } => CfgShapeTerm::Branch { true_pc, false_pc },
            CfgTerm::Exit => CfgShapeTerm::Exit,
            CfgTerm::Kill => CfgShapeTerm::Kill,
            CfgTerm::CondExit { fall_pc, .. } => CfgShapeTerm::CondExit { fall_pc },
            CfgTerm::CondKill { fall_pc, .. } => CfgShapeTerm::CondKill { fall_pc },
            CfgTerm::Indirect { .. } => CfgShapeTerm::Indirect,
        })
        .collect();
    try_structurize(&terms)
}

struct EmitState<'a> {
    cfg_blocks: &'a [CfgBlock],
    entry_origins: &'a [BlockOriginSnapshot],
    summaries: Vec<Option<BlockOriginSummary>>,
    decoded_count: u32,
}

impl<'a> EmitState<'a> {
    fn lower_cfg_block_body(
        &mut self,
        ctx: &mut AmpereLowerCtx<'_>,
        pc: usize,
    ) -> Result<(), ShaderError> {
        let Some(cfg_blk) = self.cfg_blocks.get(pc) else {
            return Ok(());
        };
        let orig = self.entry_origins.get(pc).cloned().unwrap_or_default();
        ctx.begin_cfg_block(orig);
        self.decoded_count = self.decoded_count.saturating_add(cfg_blk.control_insns);
        for insn in &cfg_blk.body {
            self.decoded_count = self.decoded_count.saturating_add(1);
            ctx.lower_instruction(insn)?;
        }
        let summary = ctx.take_block_origin_summary();
        if let Some(slot) = self.summaries.get_mut(pc) {
            *slot = Some(summary);
        }
        Ok(())
    }

    /// Emits `stmts` starting in `ctx.cur_block`. Returns `(fell_through, broke_loop)`.
    fn emit_stmts(
        &mut self,
        ctx: &mut AmpereLowerCtx<'_>,
        stmts: &[StructuredNode],
        fallthrough: Option<BlockId>,
        loop_targets: Option<(BlockId, BlockId)>,
    ) -> Result<(bool, bool), ShaderError> {
        let mut broke_loop = false;
        let mut fell_through = true;

        for stmt in stmts {
            if !fell_through {
                break;
            }
            match stmt {
                StructuredNode::Block(pc) => {
                    self.lower_cfg_block_body(ctx, *pc)?;
                    ctx.flush_dirty_locals();
                }
                StructuredNode::ExitBlock(pc) => {
                    self.lower_cfg_block_body(ctx, *pc)?;
                    ctx.flush_dirty_locals();
                    ctx.emit_fragment_outputs();
                    ctx.emit(None, Inst::Return);
                    fell_through = false;
                }
                StructuredNode::KillBlock(pc) => {
                    self.lower_cfg_block_body(ctx, *pc)?;
                    ctx.flush_dirty_locals();
                    ctx.emit(None, Inst::Discard);
                    fell_through = false;
                }
                StructuredNode::CondExitBlock(pc) => {
                    let Some(CfgTerm::CondExit { guard, second, .. }) =
                        self.cfg_blocks.get(*pc).map(|b| b.term)
                    else {
                        ctx.emit(None, Inst::Unreachable);
                        fell_through = false;
                        continue;
                    };
                    self.lower_cfg_block_body(ctx, *pc)?;
                    let cond = ctx.eval_combined_pred(guard, second);
                    ctx.flush_dirty_locals();
                    let exit_blk = ctx.program.new_block();
                    let merge_blk = ctx.program.reserve_block_id();
                    ctx.emit(
                        None,
                        Inst::CondBranch {
                            cond,
                            true_block: exit_blk,
                            false_block: merge_blk,
                            merge_block: merge_blk,
                        },
                    );
                    ctx.cur_block = exit_blk;
                    ctx.emit_fragment_outputs();
                    ctx.emit(None, Inst::Return);
                    ctx.program.push_block(merge_blk);
                    ctx.cur_block = merge_blk;
                }
                StructuredNode::CondKillBlock(pc) => {
                    let Some(CfgTerm::CondKill { guard, second, .. }) =
                        self.cfg_blocks.get(*pc).map(|b| b.term)
                    else {
                        ctx.emit(None, Inst::Unreachable);
                        fell_through = false;
                        continue;
                    };
                    self.lower_cfg_block_body(ctx, *pc)?;
                    let cond = ctx.eval_combined_pred(guard, second);
                    ctx.flush_dirty_locals();
                    let kill_blk = ctx.program.new_block();
                    let merge_blk = ctx.program.reserve_block_id();
                    ctx.emit(
                        None,
                        Inst::CondBranch {
                            cond,
                            true_block: kill_blk,
                            false_block: merge_blk,
                            merge_block: merge_blk,
                        },
                    );
                    ctx.cur_block = kill_blk;
                    ctx.emit(None, Inst::Discard);
                    ctx.program.push_block(merge_blk);
                    ctx.cur_block = merge_blk;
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
                    let Some(CfgTerm::Branch { guard, second, .. }) =
                        self.cfg_blocks.get(*pc).map(|b| b.term)
                    else {
                        ctx.emit(None, Inst::Unreachable);
                        fell_through = false;
                        continue;
                    };
                    self.lower_cfg_block_body(ctx, *pc)?;
                    let cond = ctx.eval_combined_pred(guard, second);
                    ctx.flush_dirty_locals();

                    if then_body.is_empty() && else_body.is_empty() {
                        continue;
                    }
                    let merge_blk = ctx.program.reserve_block_id();
                    if else_body.is_empty() {
                        let then_blk = ctx.program.new_block();
                        ctx.emit(
                            None,
                            Inst::CondBranch {
                                cond,
                                true_block: then_blk,
                                false_block: merge_blk,
                                merge_block: merge_blk,
                            },
                        );
                        ctx.cur_block = then_blk;
                        let (_, t_brk) =
                            self.emit_stmts(ctx, then_body, Some(merge_blk), loop_targets)?;
                        broke_loop |= t_brk;
                        ctx.program.push_block(merge_blk);
                        ctx.cur_block = merge_blk;
                    } else if then_body.is_empty() {
                        let else_blk = ctx.program.new_block();
                        ctx.emit(
                            None,
                            Inst::CondBranch {
                                cond,
                                true_block: merge_blk,
                                false_block: else_blk,
                                merge_block: merge_blk,
                            },
                        );
                        ctx.cur_block = else_blk;
                        let (_, e_brk) =
                            self.emit_stmts(ctx, else_body, Some(merge_blk), loop_targets)?;
                        broke_loop |= e_brk;
                        ctx.program.push_block(merge_blk);
                        ctx.cur_block = merge_blk;
                    } else {
                        let then_blk = ctx.program.new_block();
                        let else_blk = ctx.program.reserve_block_id();
                        ctx.emit(
                            None,
                            Inst::CondBranch {
                                cond,
                                true_block: then_blk,
                                false_block: else_blk,
                                merge_block: merge_blk,
                            },
                        );
                        ctx.cur_block = then_blk;
                        let (t_ft, t_brk) =
                            self.emit_stmts(ctx, then_body, Some(merge_blk), loop_targets)?;
                        ctx.program.push_block(else_blk);
                        ctx.cur_block = else_blk;
                        let (e_ft, e_brk) =
                            self.emit_stmts(ctx, else_body, Some(merge_blk), loop_targets)?;
                        broke_loop |= t_brk || e_brk;
                        ctx.program.push_block(merge_blk);
                        ctx.cur_block = merge_blk;
                        if !t_ft && !e_ft {
                            ctx.emit(None, Inst::Unreachable);
                            fell_through = false;
                        }
                    }
                }
                StructuredNode::Loop { body } => {
                    let loop_header = ctx.program.reserve_block_id();
                    let loop_body = ctx.program.reserve_block_id();
                    let loop_continue = ctx.program.reserve_block_id();
                    let loop_merge = ctx.program.reserve_block_id();

                    ctx.emit(None, Inst::Branch(loop_header));

                    ctx.program.push_block(loop_header);
                    ctx.cur_block = loop_header;
                    ctx.emit(
                        None,
                        Inst::LoopBranch {
                            body_block: loop_body,
                            merge_block: loop_merge,
                            continue_block: loop_continue,
                        },
                    );

                    ctx.program.push_block(loop_body);
                    ctx.cur_block = loop_body;
                    let (_, inner_broke) = self.emit_stmts(
                        ctx,
                        body,
                        Some(loop_continue),
                        Some((loop_continue, loop_merge)),
                    )?;

                    ctx.program.push_block(loop_continue);
                    ctx.cur_block = loop_continue;
                    ctx.emit(None, Inst::Branch(loop_header));

                    ctx.program.push_block(loop_merge);
                    ctx.cur_block = loop_merge;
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
                ctx.emit(None, Inst::Return);
            }
        }

        Ok((fell_through, broke_loop))
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "structured lowering threads origin snapshots, proven SSBO bases, and two-phase probe flags"
)]
pub(super) fn emit_structured_program(
    header: &MaxwellHeader,
    cfg_blocks: &[CfgBlock],
    ast: &[StructuredNode],
    config: &TranslateConfig,
    entry_origins: &[BlockOriginSnapshot],
    known_ssbos: &std::collections::BTreeSet<(u32, u32)>,
    probing: bool,
    suppress_live_in_cbuf: bool,
) -> Result<
    (
        AmpereLowerOutput,
        Vec<BlockOriginSummary>,
        bool,
        std::collections::BTreeSet<(u32, u32)>,
    ),
    ShaderError,
> {
    let mut ctx = AmpereLowerCtx::new_for_cfg(header, config);
    ctx.probing_origins = probing;
    ctx.suppress_live_in_cbuf = suppress_live_in_cbuf;
    ctx.known_ssbos = known_ssbos.clone();

    let entry_block = ctx.cur_block;
    let body_start = ctx.program.reserve_block_id();
    ctx.program.push_block(body_start);
    ctx.cur_block = body_start;

    let mut state = EmitState {
        cfg_blocks,
        entry_origins,
        summaries: (0..cfg_blocks.len()).map(|_| None).collect(),
        decoded_count: 0,
    };
    let _ = state.emit_stmts(&mut ctx, ast, None, None)?;

    // Initialize only the locals actually touched during emission in the entry block.
    ctx.cur_block = entry_block;
    ctx.init_cfg_entry_locals(None, body_start);

    let origin_missing = ctx.origin_missing;
    let found_ssbos = std::mem::take(&mut ctx.known_ssbos);
    let unknown_opcodes_mitigated = ctx.unknown_mitigated;
    let summaries = state
        .summaries
        .into_iter()
        .map(Option::unwrap_or_default)
        .collect();
    let out = AmpereLowerOutput {
        program: ctx.into_program(),
        instructions_decoded: state.decoded_count,
        unknown_opcodes_mitigated,
    };
    Ok((out, summaries, origin_missing, found_ssbos))
}
