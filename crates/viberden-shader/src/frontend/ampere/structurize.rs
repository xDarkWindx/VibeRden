//! Structured control-flow reconstruction for reducible Ampere CFGs.
//!
//! Converts reducible basic-block CFGs produced by `cfg::build_cfg` into native SPIR-V 1.3
//! structured constructs (`OpSelectionMerge`, `OpLoopMerge`, direct `break`/`continue`/`return`)
//! instead of a PC-dispatch `while { switch (pc) }` state machine. This keeps SIMT waves in
//! lockstep across loops/branches and allows host drivers (LLPC/LLVM, NV) to promote `Function`
//! locals into VGPRs and optimize loops. Irreducible CFGs or `BRX` indirect jumps return `None`
//! so `cfg::lower_general_cfg` falls back cleanly to the PC-dispatch loop.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use crate::contract::{ShaderError, TranslateConfig};
use crate::frontend::ampere::cfg::{BlockOriginSnapshot, CfgBlock, CfgTerm};
use crate::frontend::ampere::decode::AmpereGuard;
use crate::frontend::ampere::lower::{AmpereLowerCtx, AmpereLowerOutput, BlockOriginSummary};
use crate::header::MaxwellHeader;
use crate::ir::{BlockId, Inst};

const MAX_STRUCTURIZE_DEPTH: usize = 128;

#[derive(Debug)]
pub(super) enum StructuredStmt {
    Block(usize),
    ExitBlock(usize),
    KillBlock(usize),
    CondExitBlock {
        pc: usize,
        guard: AmpereGuard,
        second: AmpereGuard,
    },
    CondKillBlock {
        pc: usize,
        guard: AmpereGuard,
        second: AmpereGuard,
    },
    If {
        pc: usize,
        guard: AmpereGuard,
        second: AmpereGuard,
        then_body: Vec<StructuredStmt>,
        else_body: Vec<StructuredStmt>,
    },
    Loop {
        body: Vec<StructuredStmt>,
    },
    Continue,
    Break,
}

struct CfgAnalysis {
    n: usize,
    exit_node: usize,
    idom: Vec<Option<usize>>,
    ipdom: Vec<Option<usize>>,
    loop_bodies: BTreeMap<usize, BTreeSet<usize>>,
    loop_exits: BTreeMap<usize, Option<usize>>,
}

impl CfgAnalysis {
    fn dominates(&self, a: usize, mut b: usize) -> bool {
        if a == b {
            return true;
        }
        let mut steps = 0usize;
        while steps <= self.n {
            steps = steps.saturating_add(1);
            let Some(p) = self.idom.get(b).copied().flatten() else {
                return false;
            };
            if p == a {
                return true;
            }
            if p == b {
                return false;
            }
            b = p;
        }
        false
    }

    fn in_loop(&self, header: usize, node: usize) -> bool {
        self.loop_bodies
            .get(&header)
            .is_some_and(|body| body.contains(&node))
    }
}

/// Computes Cooper-Harvey-Kennedy immediate dominators over a directed graph rooted at `root`.
fn compute_idom(
    node_count: usize,
    root: usize,
    succs: &[Vec<usize>],
) -> (Vec<usize>, Vec<Option<usize>>, Vec<Option<usize>>) {
    // Iterative DFS post-order from `root`.
    let mut visited = vec![false; node_count];
    let mut postorder = Vec::new();
    let mut stack: Vec<(usize, usize)> = Vec::new();
    if let Some(slot) = visited.get_mut(root) {
        *slot = true;
        stack.push((root, 0));
    }
    while let Some((u, next_idx)) = stack.pop() {
        let edges = succs.get(u).map_or(&[][..], Vec::as_slice);
        if let Some(&v) = edges.get(next_idx) {
            stack.push((u, next_idx.saturating_add(1)));
            if let Some(slot) = visited.get_mut(v)
                && !*slot
            {
                *slot = true;
                stack.push((v, 0));
            }
        } else {
            postorder.push(u);
        }
    }

    let mut rpo = postorder;
    rpo.reverse();
    let mut rpo_pos: Vec<Option<usize>> = vec![None; node_count];
    for (pos, &node) in rpo.iter().enumerate() {
        if let Some(slot) = rpo_pos.get_mut(node) {
            *slot = Some(pos);
        }
    }

    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); node_count];
    for &u in &rpo {
        if let Some(edges) = succs.get(u) {
            for &v in edges {
                if rpo_pos.get(v).copied().flatten().is_some()
                    && let Some(p) = preds.get_mut(v)
                {
                    p.push(u);
                }
            }
        }
    }

    let mut idom: Vec<Option<usize>> = vec![None; node_count];
    if let Some(slot) = idom.get_mut(root) {
        *slot = Some(root);
    }

    let intersect = |mut a: usize, mut b: usize, idom: &[Option<usize>]| -> Option<usize> {
        let mut guard = 0usize;
        while a != b {
            guard = guard.saturating_add(1);
            if guard > node_count.saturating_mul(2) {
                return None;
            }
            let pa = rpo_pos.get(a).copied().flatten()?;
            let pb = rpo_pos.get(b).copied().flatten()?;
            if pa > pb {
                a = idom.get(a).copied().flatten()?;
            } else {
                b = idom.get(b).copied().flatten()?;
            }
        }
        Some(a)
    };

    let mut changed = true;
    let mut iters = 0usize;
    let max_iters = node_count.saturating_mul(4).max(32);
    while changed && iters < max_iters {
        iters = iters.saturating_add(1);
        changed = false;
        for &b in rpo.iter().skip(1) {
            let mut new_idom: Option<usize> = None;
            if let Some(ps) = preds.get(b) {
                for &p in ps {
                    if idom.get(p).copied().flatten().is_some() {
                        new_idom = match new_idom {
                            None => Some(p),
                            Some(cur) => intersect(p, cur, &idom),
                        };
                    }
                }
            }
            if let Some(slot) = idom.get_mut(b)
                && *slot != new_idom
            {
                *slot = new_idom;
                changed = true;
            }
        }
    }

    (rpo, rpo_pos, idom)
}

fn analyze_cfg(cfg_blocks: &[CfgBlock]) -> Option<CfgAnalysis> {
    let n = cfg_blocks.len();
    if n == 0 {
        return None;
    }
    let exit_node = n;
    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut succs_with_exit: Vec<Vec<usize>> = vec![Vec::new(); n.saturating_add(1)];

    for (u, blk) in cfg_blocks.iter().enumerate() {
        let (s_no_exit, s_exit) = match blk.term {
            CfgTerm::Jump(t) => {
                let t = usize::try_from(t).ok()?;
                if t >= n {
                    return None;
                }
                (vec![t], vec![t])
            }
            CfgTerm::Branch {
                true_pc, false_pc, ..
            } => {
                let t = usize::try_from(true_pc).ok()?;
                let f = usize::try_from(false_pc).ok()?;
                if t >= n || f >= n {
                    return None;
                }
                if t == f {
                    (vec![t], vec![t])
                } else {
                    (vec![t, f], vec![t, f])
                }
            }
            CfgTerm::Exit | CfgTerm::Kill => (Vec::new(), vec![exit_node]),
            CfgTerm::CondExit { fall_pc, .. } | CfgTerm::CondKill { fall_pc, .. } => {
                let f = usize::try_from(fall_pc).ok()?;
                if f >= n {
                    return None;
                }
                (vec![f], vec![f, exit_node])
            }
            CfgTerm::Indirect { .. } => return None,
        };
        if let Some(slot) = succs.get_mut(u) {
            *slot = s_no_exit;
        }
        if let Some(slot) = succs_with_exit.get_mut(u) {
            *slot = s_exit;
        }
    }

    let (rpo, rpo_pos, idom) = compute_idom(n, 0, &succs);

    // Build reachable predecessor lists for loop body discovery.
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    for &u in &rpo {
        if let Some(edges) = succs.get(u) {
            for &v in edges {
                if rpo_pos.get(v).copied().flatten().is_some()
                    && let Some(p) = preds.get_mut(v)
                {
                    p.push(u);
                }
            }
        }
    }

    let mut analysis = CfgAnalysis {
        n,
        exit_node,
        idom,
        ipdom: Vec::new(),
        loop_bodies: BTreeMap::new(),
        loop_exits: BTreeMap::new(),
    };

    // Detect back-edges (`rpo_pos[v] <= rpo_pos[u]`) and verify reducibility (`v` dominates `u`).
    let mut back_edges: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for &u in &rpo {
        let pu = rpo_pos.get(u).copied().flatten()?;
        if let Some(edges) = succs.get(u) {
            for &v in edges {
                let pv = rpo_pos.get(v).copied().flatten()?;
                if pv <= pu {
                    if !analysis.dominates(v, u) {
                        // Irreducible multi-entry loop: fall back to PC-dispatch.
                        return None;
                    }
                    back_edges.entry(v).or_default().push(u);
                }
            }
        }
    }

    // Compute natural loop body and unique non-EXIT loop exit for each header.
    for (header, sources) in back_edges {
        let mut body = BTreeSet::new();
        body.insert(header);
        let mut work = VecDeque::new();
        for src in sources {
            if body.insert(src) {
                work.push_back(src);
            }
        }
        while let Some(cur) = work.pop_front() {
            if let Some(ps) = preds.get(cur) {
                for &p in ps {
                    if body.insert(p) {
                        work.push_back(p);
                    }
                }
            }
        }
        let mut exits = BTreeSet::new();
        for &u in &body {
            if let Some(edges) = succs.get(u) {
                for &v in edges {
                    if !body.contains(&v) {
                        exits.insert(v);
                    }
                }
            }
        }
        if exits.len() > 1 {
            // Multi-exit loop: fall back to PC-dispatch.
            return None;
        }
        analysis.loop_exits.insert(header, exits.into_iter().next());
        analysis.loop_bodies.insert(header, body);
    }

    // Verify strict loop nesting (disjoint or strict containment for distinct headers).
    let headers: Vec<usize> = analysis.loop_bodies.keys().copied().collect();
    for i in 0..headers.len() {
        for j in (i.saturating_add(1))..headers.len() {
            let (Some(&h1), Some(&h2)) = (headers.get(i), headers.get(j)) else {
                continue;
            };
            let (Some(b1), Some(b2)) = (
                analysis.loop_bodies.get(&h1),
                analysis.loop_bodies.get(&h2),
            ) else {
                continue;
            };
            let overlaps = b1.iter().any(|x| b2.contains(x));
            if overlaps && !b1.is_subset(b2) && !b2.is_subset(b1) {
                return None;
            }
        }
    }

    // Compute post-dominators on the reverse CFG rooted at `exit_node`.
    let mut rev_succs: Vec<Vec<usize>> = vec![Vec::new(); n.saturating_add(1)];
    for &u in &rpo {
        if let Some(edges) = succs_with_exit.get(u) {
            for &v in edges {
                if let Some(slot) = rev_succs.get_mut(v) {
                    slot.push(u);
                }
            }
        }
    }
    let (_, _, ipdom) = compute_idom(n.saturating_add(1), exit_node, &rev_succs);
    analysis.ipdom = ipdom;

    Some(analysis)
}

struct AstBuilder<'a> {
    cfg_blocks: &'a [CfgBlock],
    analysis: &'a CfgAnalysis,
    placed: BTreeSet<usize>,
}

impl<'a> AstBuilder<'a> {
    fn compute_selection_merge(
        &self,
        cur: usize,
        stop: Option<usize>,
        loop_ctx: Option<(usize, Option<usize>)>,
    ) -> Option<usize> {
        let m = self.analysis.ipdom.get(cur).copied().flatten()?;
        if m == self.analysis.exit_node || m == cur {
            return None;
        }
        if Some(m) == stop {
            return None;
        }
        if let Some((lh, le)) = loop_ctx {
            if m == lh || Some(m) == le || !self.analysis.in_loop(lh, m) {
                return None;
            }
        }
        if !self.analysis.dominates(cur, m) {
            return None;
        }
        if self.placed.contains(&m) {
            return None;
        }
        Some(m)
    }

    fn build_loop_body(
        &mut self,
        header: usize,
        exit: Option<usize>,
        depth: usize,
    ) -> Result<Vec<StructuredStmt>, ()> {
        if depth >= MAX_STRUCTURIZE_DEPTH {
            return Err(());
        }
        let loop_ctx = Some((header, exit));
        let mut stmts = Vec::new();
        let next = self.emit_block_and_step(header, None, loop_ctx, depth, &mut stmts)?;
        if let Some(next_pc) = next {
            let tail = self.build_region(next_pc, None, loop_ctx, depth.saturating_add(1))?;
            stmts.extend(tail);
        }
        Ok(stmts)
    }

    fn emit_block_and_step(
        &mut self,
        cur: usize,
        stop: Option<usize>,
        loop_ctx: Option<(usize, Option<usize>)>,
        depth: usize,
        stmts: &mut Vec<StructuredStmt>,
    ) -> Result<Option<usize>, ()> {
        let blk = self.cfg_blocks.get(cur).ok_or(())?;
        match blk.term {
            CfgTerm::Jump(dst) => {
                stmts.push(StructuredStmt::Block(cur));
                Ok(Some(usize::try_from(dst).map_err(|_| ())?))
            }
            CfgTerm::Exit => {
                stmts.push(StructuredStmt::ExitBlock(cur));
                Ok(None)
            }
            CfgTerm::Kill => {
                stmts.push(StructuredStmt::KillBlock(cur));
                Ok(None)
            }
            CfgTerm::CondExit {
                guard,
                second,
                fall_pc,
            } => {
                stmts.push(StructuredStmt::CondExitBlock {
                    pc: cur,
                    guard,
                    second,
                });
                Ok(Some(usize::try_from(fall_pc).map_err(|_| ())?))
            }
            CfgTerm::CondKill {
                guard,
                second,
                fall_pc,
            } => {
                stmts.push(StructuredStmt::CondKillBlock {
                    pc: cur,
                    guard,
                    second,
                });
                Ok(Some(usize::try_from(fall_pc).map_err(|_| ())?))
            }
            CfgTerm::Branch {
                guard,
                second,
                true_pc,
                false_pc,
            } => {
                let t = usize::try_from(true_pc).map_err(|_| ())?;
                let f = usize::try_from(false_pc).map_err(|_| ())?;
                if t == f {
                    stmts.push(StructuredStmt::Block(cur));
                    return Ok(Some(t));
                }
                let merge = self.compute_selection_merge(cur, stop, loop_ctx);
                let arm_stop = merge.or(stop);
                let then_body =
                    self.build_region(t, arm_stop, loop_ctx, depth.saturating_add(1))?;
                let else_body =
                    self.build_region(f, arm_stop, loop_ctx, depth.saturating_add(1))?;
                stmts.push(StructuredStmt::If {
                    pc: cur,
                    guard,
                    second,
                    then_body,
                    else_body,
                });
                Ok(merge)
            }
            CfgTerm::Indirect { .. } => Err(()),
        }
    }

    fn build_region(
        &mut self,
        start: usize,
        stop: Option<usize>,
        loop_ctx: Option<(usize, Option<usize>)>,
        depth: usize,
    ) -> Result<Vec<StructuredStmt>, ()> {
        if depth >= MAX_STRUCTURIZE_DEPTH {
            return Err(());
        }
        let mut stmts = Vec::new();
        let mut cur = start;
        let mut steps = 0usize;
        loop {
            steps = steps.saturating_add(1);
            if steps > self.analysis.n.saturating_add(4) {
                return Err(());
            }
            if Some(cur) == stop {
                return Ok(stmts);
            }
            if let Some((lh, le)) = loop_ctx {
                if cur == lh {
                    stmts.push(StructuredStmt::Continue);
                    return Ok(stmts);
                }
                if Some(cur) == le {
                    stmts.push(StructuredStmt::Break);
                    return Ok(stmts);
                }
                if !self.analysis.in_loop(lh, cur) {
                    return Err(());
                }
            }
            if !self.placed.insert(cur) {
                return Err(());
            }
            if let Some(&exit) = self.analysis.loop_exits.get(&cur)
                && loop_ctx.is_none_or(|(lh, _)| lh != cur)
            {
                let body = self.build_loop_body(cur, exit, depth.saturating_add(1))?;
                stmts.push(StructuredStmt::Loop { body });
                match exit {
                    Some(e) => {
                        cur = e;
                        continue;
                    }
                    None => return Ok(stmts),
                }
            }
            match self.emit_block_and_step(cur, stop, loop_ctx, depth, &mut stmts)? {
                Some(next) => cur = next,
                None => return Ok(stmts),
            }
        }
    }
}

/// Attempts to reconstruct a strictly-nested structured AST from `cfg_blocks`.
pub(super) fn try_structurize_cfg(cfg_blocks: &[CfgBlock]) -> Option<Vec<StructuredStmt>> {
    let analysis = analyze_cfg(cfg_blocks)?;
    let mut builder = AstBuilder {
        cfg_blocks,
        analysis: &analysis,
        placed: BTreeSet::new(),
    };
    builder.build_region(0, None, None, 0).ok()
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
        let (r_orig, u_orig) = self.entry_origins.get(pc).cloned().unwrap_or_default();
        ctx.begin_cfg_block(r_orig, u_orig);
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
        stmts: &[StructuredStmt],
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
                StructuredStmt::Block(pc) => {
                    self.lower_cfg_block_body(ctx, *pc)?;
                    ctx.flush_dirty_locals();
                }
                StructuredStmt::ExitBlock(pc) => {
                    self.lower_cfg_block_body(ctx, *pc)?;
                    ctx.flush_dirty_locals();
                    ctx.emit_fragment_outputs();
                    ctx.emit(None, Inst::Return);
                    fell_through = false;
                }
                StructuredStmt::KillBlock(pc) => {
                    self.lower_cfg_block_body(ctx, *pc)?;
                    ctx.flush_dirty_locals();
                    ctx.emit(None, Inst::Discard);
                    fell_through = false;
                }
                StructuredStmt::CondExitBlock { pc, guard, second } => {
                    self.lower_cfg_block_body(ctx, *pc)?;
                    let cond = ctx.eval_combined_pred(*guard, *second);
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
                StructuredStmt::CondKillBlock { pc, guard, second } => {
                    self.lower_cfg_block_body(ctx, *pc)?;
                    let cond = ctx.eval_combined_pred(*guard, *second);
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
                StructuredStmt::Continue => {
                    if let Some((cont_blk, _)) = loop_targets {
                        ctx.emit(None, Inst::Branch(cont_blk));
                    } else {
                        ctx.emit(None, Inst::Unreachable);
                    }
                    fell_through = false;
                }
                StructuredStmt::Break => {
                    if let Some((_, break_blk)) = loop_targets {
                        ctx.emit(None, Inst::Branch(break_blk));
                        broke_loop = true;
                    } else {
                        ctx.emit(None, Inst::Unreachable);
                    }
                    fell_through = false;
                }
                StructuredStmt::If {
                    pc,
                    guard,
                    second,
                    then_body,
                    else_body,
                } => {
                    self.lower_cfg_block_body(ctx, *pc)?;
                    let cond = ctx.eval_combined_pred(*guard, *second);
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
                StructuredStmt::Loop { body } => {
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

pub(super) fn emit_structured_program(
    header: &MaxwellHeader,
    cfg_blocks: &[CfgBlock],
    ast: &[StructuredStmt],
    config: &TranslateConfig,
    entry_origins: &[BlockOriginSnapshot],
    probing: bool,
) -> Result<(AmpereLowerOutput, Vec<BlockOriginSummary>, bool), ShaderError> {
    let mut ctx = AmpereLowerCtx::new_for_cfg(header, config);
    ctx.probing_origins = probing;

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
    Ok((out, summaries, origin_missing))
}
