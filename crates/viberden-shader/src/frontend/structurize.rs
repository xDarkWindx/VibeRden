//! Architecture-agnostic structured control-flow reconstruction for reducible CFGs.
//!
//! Converts reducible basic-block CFGs (Maxwell `SM_53` and Ampere `SM_86`/`SM_87`) into native
//! SPIR-V 1.3 structured constructs (`OpSelectionMerge`, `OpLoopMerge`, direct
//! `break`/`continue`/`return`) instead of a PC-dispatch `while { switch (pc) }` state machine.
//! This keeps SIMT waves in lockstep across divergent branches (essential for `BAR.SYNC` /
//! `OpControlBarrier` uniform control flow!) and lets host drivers (LLPC/LLVM, NV) promote
//! `Function` locals into VGPRs and optimize loops. Irreducible CFGs, multi-exit loops, or
//! indirect `BRX`/`JMX` jumps return `None` so callers fall back cleanly to the PC-dispatch loop.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

const MAX_STRUCTURIZE_DEPTH: usize = 128;

/// Backend-agnostic basic-block terminator shape used by [`try_structurize`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CfgShapeTerm {
    Jump(u32),
    Branch { true_pc: u32, false_pc: u32 },
    Exit,
    Kill,
    CondExit { fall_pc: u32 },
    CondKill { fall_pc: u32 },
    Indirect,
}

/// Strictly-nested structured control-flow AST node referencing basic-block indices (`pc`).
#[derive(Debug)]
pub(crate) enum StructuredNode {
    Block(usize),
    ExitBlock(usize),
    KillBlock(usize),
    CondExitBlock(usize),
    CondKillBlock(usize),
    If {
        pc: usize,
        then_body: Vec<StructuredNode>,
        else_body: Vec<StructuredNode>,
    },
    Loop {
        body: Vec<StructuredNode>,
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

fn analyze_cfg(terms: &[CfgShapeTerm]) -> Option<CfgAnalysis> {
    let n = terms.len();
    if n == 0 {
        return None;
    }
    let exit_node = n;
    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut succs_with_exit: Vec<Vec<usize>> = vec![Vec::new(); n.saturating_add(1)];

    for (u, &term) in terms.iter().enumerate() {
        let (s_no_exit, s_exit) = match term {
            CfgShapeTerm::Jump(t) => {
                let t = usize::try_from(t).ok()?;
                if t >= n {
                    return None;
                }
                (vec![t], vec![t])
            }
            CfgShapeTerm::Branch { true_pc, false_pc } => {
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
            CfgShapeTerm::Exit | CfgShapeTerm::Kill => (Vec::new(), vec![exit_node]),
            CfgShapeTerm::CondExit { fall_pc } | CfgShapeTerm::CondKill { fall_pc } => {
                let f = usize::try_from(fall_pc).ok()?;
                if f >= n {
                    return None;
                }
                (vec![f], vec![f, exit_node])
            }
            CfgShapeTerm::Indirect => return None,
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
    terms: &'a [CfgShapeTerm],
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
    ) -> Result<Vec<StructuredNode>, ()> {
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
        stmts: &mut Vec<StructuredNode>,
    ) -> Result<Option<usize>, ()> {
        let term = *self.terms.get(cur).ok_or(())?;
        match term {
            CfgShapeTerm::Jump(dst) => {
                stmts.push(StructuredNode::Block(cur));
                Ok(Some(usize::try_from(dst).map_err(|_| ())?))
            }
            CfgShapeTerm::Exit => {
                stmts.push(StructuredNode::ExitBlock(cur));
                Ok(None)
            }
            CfgShapeTerm::Kill => {
                stmts.push(StructuredNode::KillBlock(cur));
                Ok(None)
            }
            CfgShapeTerm::CondExit { fall_pc } => {
                stmts.push(StructuredNode::CondExitBlock(cur));
                Ok(Some(usize::try_from(fall_pc).map_err(|_| ())?))
            }
            CfgShapeTerm::CondKill { fall_pc } => {
                stmts.push(StructuredNode::CondKillBlock(cur));
                Ok(Some(usize::try_from(fall_pc).map_err(|_| ())?))
            }
            CfgShapeTerm::Branch { true_pc, false_pc } => {
                let t = usize::try_from(true_pc).map_err(|_| ())?;
                let f = usize::try_from(false_pc).map_err(|_| ())?;
                if t == f {
                    stmts.push(StructuredNode::Block(cur));
                    return Ok(Some(t));
                }
                let merge = self.compute_selection_merge(cur, stop, loop_ctx);
                let arm_stop = merge.or(stop);
                let then_body =
                    self.build_region(t, arm_stop, loop_ctx, depth.saturating_add(1))?;
                let else_body =
                    self.build_region(f, arm_stop, loop_ctx, depth.saturating_add(1))?;
                stmts.push(StructuredNode::If {
                    pc: cur,
                    then_body,
                    else_body,
                });
                Ok(merge)
            }
            CfgShapeTerm::Indirect => Err(()),
        }
    }

    fn build_region(
        &mut self,
        start: usize,
        stop: Option<usize>,
        loop_ctx: Option<(usize, Option<usize>)>,
        depth: usize,
    ) -> Result<Vec<StructuredNode>, ()> {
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
                    stmts.push(StructuredNode::Continue);
                    return Ok(stmts);
                }
                if Some(cur) == le {
                    stmts.push(StructuredNode::Break);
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
                stmts.push(StructuredNode::Loop { body });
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

/// Attempts to reconstruct a strictly-nested structured AST from basic-block terminators `terms`.
pub(crate) fn try_structurize(terms: &[CfgShapeTerm]) -> Option<Vec<StructuredNode>> {
    let analysis = analyze_cfg(terms)?;
    let mut builder = AstBuilder {
        terms,
        analysis: &analysis,
        placed: BTreeSet::new(),
    };
    builder.build_region(0, None, None, 0).ok()
}
