//! Architecture-agnostic structured control-flow reconstruction.
//!
//! Converts basic-block CFGs (Maxwell `SM_53` and Ampere `SM_86`/`SM_87`) into native SPIR-V 1.3
//! structured constructs (`OpSelectionMerge`, `OpLoopMerge`, direct `break`/`continue`/`return`)
//! instead of a PC-dispatch `while { switch (pc) }` state machine. This keeps SIMT waves in lockstep
//! across divergent branches (essential for `BAR.SYNC` / `OpControlBarrier` uniform control flow!)
//! and lets host drivers (LLPC/LLVM, NV) promote `Function` locals into VGPRs and optimize loops: a
//! state machine keeps every guest register alive across the whole program, which costs the driver
//! tens of seconds on a large shader.
//!
//! The shape comes from the dominator tree (Ramsey, "Beyond Relooper", ICFP 2022): a block that
//! several paths reach, or that a loop leaves for, is placed right after the construct of its
//! dominator, and everything else goes where its only predecessor jumps. SPIR-V has no jump to an
//! outer construct, so a path that has to skip code runs inside a loop of one iteration that it
//! breaks out of, and one that leaves several constructs at once names its destination in the route
//! variable, which is tested after each of them.
//!
//! A loop that is entered at several blocks first gets a header of its own: every jump to one of
//! those blocks goes through it, with the block named in the entry variable.
//!
//! Only a CFG nested too deep returns `None`, so callers fall back to the PC-dispatch loop.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

const MAX_STRUCTURIZE_DEPTH: usize = 256;
/// Loops that may get a header of their own.
const MAX_ADDED_HEADERS: usize = 64;
/// Route value that names no block.
pub(crate) const NO_ROUTE: u32 = u32::MAX;

/// Backend-agnostic basic-block terminator shape used by [`try_structurize`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum CfgShapeTerm {
    Jump(u32),
    Branch {
        true_pc: u32,
        false_pc: u32,
    },
    Exit,
    Kill,
    CondExit {
        fall_pc: u32,
    },
    CondKill {
        fall_pc: u32,
    },
    /// A jump through a table: the route that names each target, and the target.
    Indirect(Vec<(u32, u32)>),
    /// Added in front of a block that a loop is entered at: goes to `header` for that block.
    Enter {
        entry: u32,
        header: u32,
    },
    /// Added as the header of a loop that is entered at each of these blocks.
    Header(Vec<(u32, u32)>),
}

/// A variable that names the block to run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RouteVar {
    /// Where a path that leaves several constructs at once goes, or the target of a jump table.
    Exit,
    /// Where a loop with several entries starts.
    Entry,
}

/// Strictly-nested structured control-flow AST node referencing basic-block indices (`pc`).
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum StructuredNode {
    Block(usize),
    ExitBlock(usize),
    KillBlock(usize),
    CondExitBlock(usize),
    CondKillBlock(usize),
    /// A block that ends in a jump through a table: [`RouteVar::Exit`] becomes the block it jumps to, or
    /// [`NO_ROUTE`] when the table has no entry for the value.
    IndirectBlock(usize),
    If {
        pc: usize,
        then_body: Vec<StructuredNode>,
        else_body: Vec<StructuredNode>,
    },
    /// Tests whether the variable names this block.
    IfRoute {
        var: RouteVar,
        route: u32,
        then_body: Vec<StructuredNode>,
        else_body: Vec<StructuredNode>,
    },
    SetRoute(RouteVar, u32),
    Loop {
        body: Vec<StructuredNode>,
    },
    Continue,
    Break,
    /// Ends the program without its outputs.
    Leave,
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

/// Where each block of a reducible CFG goes.
struct CfgAnalysis {
    /// Position of each reachable block in reverse postorder.
    order: Vec<Option<usize>>,
    headers: BTreeSet<usize>,
    /// Blocks placed after the construct of the key, inside the loop that the key heads if it does.
    after: BTreeMap<usize, Vec<usize>>,
    /// Blocks placed after the loop that the key heads.
    after_loop: BTreeMap<usize, Vec<usize>>,
    /// All blocks in `after` and `after_loop`.
    placed_after: BTreeSet<usize>,
}

impl CfgAnalysis {
    fn position(&self, block: usize) -> Option<usize> {
        self.order.get(block).copied().flatten()
    }
}

fn dominates(idom: &[Option<usize>], a: usize, mut b: usize) -> bool {
    for _ in 0..=idom.len() {
        if a == b {
            return true;
        }
        match idom.get(b).copied().flatten() {
            Some(p) if p != b => b = p,
            _ => return false,
        }
    }
    false
}

fn successors(term: &CfgShapeTerm, block_count: usize) -> Option<Vec<usize>> {
    let targets = match term {
        CfgShapeTerm::Jump(t) => vec![*t],
        CfgShapeTerm::Branch { true_pc, false_pc } => vec![*true_pc, *false_pc],
        CfgShapeTerm::CondExit { fall_pc } | CfgShapeTerm::CondKill { fall_pc } => vec![*fall_pc],
        CfgShapeTerm::Exit | CfgShapeTerm::Kill => Vec::new(),
        CfgShapeTerm::Indirect(targets) | CfgShapeTerm::Header(targets) => {
            targets.iter().map(|&(_, to)| to).collect()
        }
        CfgShapeTerm::Enter { header, .. } => vec![*header],
    };
    let mut out: Vec<usize> = Vec::with_capacity(targets.len());
    for t in targets {
        let t = usize::try_from(t).ok().filter(|&t| t < block_count)?;
        if !out.contains(&t) {
            out.push(t);
        }
    }
    Some(out)
}

/// The blocks that `start` leads to through `edges`, staying among the blocks for which `inside` holds.
fn reach(start: usize, edges: &[Vec<usize>], inside: impl Fn(usize) -> bool) -> BTreeSet<usize> {
    let mut out = BTreeSet::from([start]);
    let mut work = vec![start];
    while let Some(u) = work.pop() {
        for &v in edges.get(u).map_or(&[][..], Vec::as_slice) {
            if inside(v) && out.insert(v) {
                work.push(v);
            }
        }
    }
    out
}

/// Finds a loop that is entered at several blocks. Returns its blocks, and those.
fn find_entries(terms: &[CfgShapeTerm]) -> Option<(BTreeSet<usize>, Vec<usize>)> {
    let n = terms.len();
    let succs: Vec<Vec<usize>> = terms
        .iter()
        .map(|term| successors(term, n))
        .collect::<Option<_>>()?;
    let (rpo, order, idom) = compute_idom(n, 0, &succs);
    let position = |b: usize| order.get(b).copied().flatten();
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut second_entry = None;
    for &u in &rpo {
        for &v in succs.get(u)? {
            preds.get_mut(v)?.push(u);
            if position(v)? <= position(u)? && !dominates(&idom, v, u) {
                second_entry = Some(v);
            }
        }
    }
    // Every entry has the same dominator outside the loop: the loop is what stays below it.
    let block = second_entry?;
    let above = idom.get(block).copied().flatten()?;
    let below = |b: usize| b != above && dominates(&idom, above, b);
    let ahead = reach(block, &succs, below);
    let behind = reach(block, &preds, below);
    let body: BTreeSet<usize> = ahead.intersection(&behind).copied().collect();
    let entered = |b: usize| {
        preds
            .get(b)
            .is_some_and(|ps| ps.iter().any(|p| !body.contains(p)))
    };
    let entries = body.iter().copied().filter(|&b| entered(b)).collect();
    Some((body, entries))
}

/// Gives each loop that is entered at several blocks a header that all of its entries go through.
fn add_headers(terms: &mut Vec<CfgShapeTerm>) -> Option<()> {
    for _ in 0..MAX_ADDED_HEADERS {
        let Some((body, entries)) = find_entries(terms) else {
            return Some(());
        };
        let header = u32::try_from(terms.len()).ok()?;
        let mut added = vec![CfgShapeTerm::Header(
            entries
                .iter()
                .map(|&entry| u32::try_from(entry).ok().map(|entry| (entry, entry)))
                .collect::<Option<_>>()?,
        )];
        // Jumps from inside the loop get blocks of their own: one that both sides shared would be
        // a part of the loop that is entered from outside, like the entry that it stands for.
        for from_inside in [false, true] {
            let mut enter: BTreeMap<u32, u32> = BTreeMap::new();
            for &entry in &entries {
                let entry = u32::try_from(entry).ok()?;
                let id = header.checked_add(u32::try_from(added.len()).ok()?)?;
                enter.insert(entry, id);
                added.push(CfgShapeTerm::Enter { entry, header });
            }
            for (block, term) in terms.iter_mut().enumerate() {
                if body.contains(&block) == from_inside {
                    redirect(term, &enter);
                }
            }
        }
        terms.append(&mut added);
    }
    None
}

/// Sends the jumps of `term` to the blocks that stand for their targets.
fn redirect(term: &mut CfgShapeTerm, stand_ins: &BTreeMap<u32, u32>) {
    let redirect = |to: &mut u32| {
        if let Some(&id) = stand_ins.get(to) {
            *to = id;
        }
    };
    match term {
        CfgShapeTerm::Jump(to)
        | CfgShapeTerm::CondExit { fall_pc: to }
        | CfgShapeTerm::CondKill { fall_pc: to }
        | CfgShapeTerm::Enter { header: to, .. } => redirect(to),
        CfgShapeTerm::Branch { true_pc, false_pc } => {
            redirect(true_pc);
            redirect(false_pc);
        }
        CfgShapeTerm::Indirect(targets) | CfgShapeTerm::Header(targets) => {
            for (_, to) in targets {
                redirect(to);
            }
        }
        CfgShapeTerm::Exit | CfgShapeTerm::Kill => {}
    }
}

/// Finds the loops of the CFG and where each block goes, or `None` for an irreducible one.
fn analyze_cfg(terms: &[CfgShapeTerm]) -> Option<CfgAnalysis> {
    let n = terms.len();
    if n == 0 {
        return None;
    }
    let mut succs: Vec<Vec<usize>> = Vec::with_capacity(n);
    for term in terms {
        succs.push(successors(term, n)?);
    }
    let (rpo, order, idom) = compute_idom(n, 0, &succs);
    let position = |b: usize| order.get(b).copied().flatten();

    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut back_edges: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for &u in &rpo {
        for &v in succs.get(u)? {
            preds.get_mut(v)?.push(u);
            if position(v)? <= position(u)? {
                if !dominates(&idom, v, u) {
                    return None;
                }
                back_edges.entry(v).or_default().push(u);
            }
        }
    }

    let mut loops: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
    for (header, sources) in back_edges {
        let mut body = BTreeSet::from([header]);
        let mut work = VecDeque::from(sources);
        while let Some(cur) = work.pop_front() {
            if body.insert(cur) {
                work.extend(preds.get(cur)?);
            }
        }
        loops.insert(header, body);
    }

    let mut analysis = CfgAnalysis {
        order: Vec::new(),
        headers: loops.keys().copied().collect(),
        after: BTreeMap::new(),
        after_loop: BTreeMap::new(),
        placed_after: BTreeSet::new(),
    };
    // Reverse postorder: a construct's followers are then listed in the order they run.
    for &block in rpo.iter().skip(1) {
        let mut entries = 0usize;
        for &p in preds.get(block)? {
            if position(p)? < position(block)? {
                entries = entries.saturating_add(1);
            }
        }
        let dominator = idom.get(block).copied().flatten()?;
        // The outermost loop that a path to this block leaves. Its header dominates the block, and
        // comes before the headers of the loops inside it.
        let left = loops
            .iter()
            .filter(|(_, body)| body.contains(&dominator) && !body.contains(&block))
            .max_by_key(|(_, body)| body.len())
            .map(|(&header, _)| header);
        let followers = if let Some(header) = left {
            analysis.after_loop.entry(header).or_default()
        } else if entries > 1 {
            analysis.after.entry(dominator).or_default()
        } else {
            continue;
        };
        followers.push(block);
        analysis.placed_after.insert(block);
    }
    analysis.order = order;
    Some(analysis)
}

/// The program as nested constructs with jumps to any block placed around them.
enum Shape {
    Leaf(StructuredNode),
    If {
        pc: usize,
        then_body: Vec<Shape>,
        else_body: Vec<Shape>,
    },
    IfRoute {
        var: RouteVar,
        route: u32,
        then_body: Vec<Shape>,
        else_body: Vec<Shape>,
    },
    Goto(usize),
    /// The code of `next` follows this one: `body` jumps there by leaving the scope.
    Scope {
        next: usize,
        body: Vec<Shape>,
    },
    Loop {
        header: usize,
        body: Vec<Shape>,
    },
}

struct ShapeBuilder<'a> {
    terms: &'a [CfgShapeTerm],
    analysis: &'a CfgAnalysis,
}

/// How the code of a block ends.
enum BlockEnd {
    /// The code of this block comes right after it.
    Falls(usize),
    Jumps,
}

impl ShapeBuilder<'_> {
    /// The code of `block` and of everything that it dominates.
    ///
    /// Only nesting recurses: a program is mostly a long row of constructs.
    fn tree(&self, block: usize, depth: usize) -> Option<Vec<Shape>> {
        if depth >= MAX_STRUCTURIZE_DEPTH {
            return None;
        }
        let deeper = depth.saturating_add(1);
        let mut out = Vec::new();
        let mut cur = block;
        loop {
            let is_header = self.analysis.headers.contains(&cur);
            let mut after = self.analysis.after.get(&cur).cloned().unwrap_or_default();
            let mut code = Vec::new();
            if let BlockEnd::Falls(next) = self.block(cur, depth, &mut code)? {
                if after.is_empty() && !is_header {
                    out.append(&mut code);
                    cur = next;
                    continue;
                }
                code.extend(self.tree(next, deeper)?);
            }
            if is_header {
                for next in after {
                    code = vec![Shape::Scope { next, body: code }];
                    code.extend(self.tree(next, deeper)?);
                }
                code = vec![Shape::Loop {
                    header: cur,
                    body: code,
                }];
                after = self
                    .analysis
                    .after_loop
                    .get(&cur)
                    .cloned()
                    .unwrap_or_default();
            }
            let last = after.pop();
            for next in after {
                code = vec![Shape::Scope { next, body: code }];
                code.extend(self.tree(next, deeper)?);
            }
            let Some(next) = last else {
                out.append(&mut code);
                return Some(out);
            };
            out.push(Shape::Scope { next, body: code });
            cur = next;
        }
    }

    /// Whether a jump goes to code that is not written where the jump is.
    fn is_elsewhere(&self, from: usize, to: usize) -> Option<bool> {
        let backward = self.analysis.position(to)? <= self.analysis.position(from)?;
        Some(backward || self.analysis.placed_after.contains(&to))
    }

    fn jump(&self, from: usize, to: usize, depth: usize) -> Option<Vec<Shape>> {
        if self.is_elsewhere(from, to)? {
            Some(vec![Shape::Goto(to)])
        } else {
            self.tree(to, depth.saturating_add(1))
        }
    }

    /// Goes to the target that `var` names, or on to `other`.
    fn arms(
        &self,
        block: usize,
        var: RouteVar,
        targets: &[(u32, u32)],
        other: Vec<Shape>,
        depth: usize,
    ) -> Option<Vec<Shape>> {
        let mut distinct = targets.to_vec();
        distinct.sort_unstable();
        distinct.dedup();
        let mut arms = other;
        for (route, to) in distinct.into_iter().rev() {
            arms = vec![Shape::IfRoute {
                var,
                route,
                then_body: self.jump(block, usize::try_from(to).ok()?, depth)?,
                else_body: arms,
            }];
        }
        Some(arms)
    }

    /// The code of `block` alone.
    fn block(&self, block: usize, depth: usize, out: &mut Vec<Shape>) -> Option<BlockEnd> {
        let pc = |raw: u32| usize::try_from(raw).ok();
        let mut end = BlockEnd::Jumps;
        match self.terms.get(block)? {
            CfgShapeTerm::Jump(to) => {
                out.push(Shape::Leaf(StructuredNode::Block(block)));
                end = BlockEnd::Falls(pc(*to)?);
            }
            CfgShapeTerm::Exit => out.push(Shape::Leaf(StructuredNode::ExitBlock(block))),
            CfgShapeTerm::Kill => out.push(Shape::Leaf(StructuredNode::KillBlock(block))),
            CfgShapeTerm::CondExit { fall_pc } => {
                out.push(Shape::Leaf(StructuredNode::CondExitBlock(block)));
                end = BlockEnd::Falls(pc(*fall_pc)?);
            }
            CfgShapeTerm::CondKill { fall_pc } => {
                out.push(Shape::Leaf(StructuredNode::CondKillBlock(block)));
                end = BlockEnd::Falls(pc(*fall_pc)?);
            }
            CfgShapeTerm::Branch { true_pc, false_pc } if true_pc == false_pc => {
                out.push(Shape::Leaf(StructuredNode::Block(block)));
                end = BlockEnd::Falls(pc(*true_pc)?);
            }
            CfgShapeTerm::Branch { true_pc, false_pc } => out.push(Shape::If {
                pc: block,
                then_body: self.jump(block, pc(*true_pc)?, depth)?,
                else_body: self.jump(block, pc(*false_pc)?, depth)?,
            }),
            CfgShapeTerm::Indirect(targets) => {
                out.push(Shape::Leaf(StructuredNode::IndirectBlock(block)));
                let leave = vec![Shape::Leaf(StructuredNode::Leave)];
                out.extend(self.arms(block, RouteVar::Exit, targets, leave, depth)?);
            }
            CfgShapeTerm::Enter { entry, header } => {
                let node = StructuredNode::SetRoute(RouteVar::Entry, *entry);
                out.push(Shape::Leaf(node));
                end = BlockEnd::Falls(pc(*header)?);
            }
            CfgShapeTerm::Header(entries) => {
                let (&(_, last), others) = entries.split_last()?;
                let last = self.jump(block, pc(last)?, depth)?;
                out.extend(self.arms(block, RouteVar::Entry, others, last, depth)?);
            }
        }
        if let BlockEnd::Falls(to) = end
            && self.is_elsewhere(block, to)?
        {
            out.push(Shape::Goto(to));
            end = BlockEnd::Jumps;
        }
        Some(end)
    }
}

/// A SPIR-V loop around the code being resolved.
struct Frame {
    /// The block that runs after this loop, when leaving it is enough to get there.
    on_break: Option<usize>,
    /// The block that this loop starts over from.
    on_continue: Option<usize>,
    /// Whether some path reaches `on_break`.
    breaks: bool,
    /// Blocks further out that some path inside jumps to.
    crossing: BTreeSet<usize>,
}

/// Turns the jumps of a [`Shape`] into the ones that SPIR-V has.
#[derive(Default)]
struct JumpResolver {
    frames: Vec<Frame>,
    /// Blocks whose scope has to be a loop, for a path that skips the rest of it.
    looped: BTreeSet<usize>,
    /// Blocks that no enclosing loop leads to, for the next attempt to put in `looped`.
    unreached: BTreeSet<usize>,
}

impl JumpResolver {
    /// `next` is the block that runs when `shapes` ends.
    fn body(&mut self, shapes: &[Shape], next: Option<usize>) -> Option<Vec<StructuredNode>> {
        let mut out = Vec::new();
        for shape in shapes {
            match shape {
                Shape::Leaf(node) => out.push(match *node {
                    StructuredNode::Block(pc) => StructuredNode::Block(pc),
                    StructuredNode::ExitBlock(pc) => StructuredNode::ExitBlock(pc),
                    StructuredNode::KillBlock(pc) => StructuredNode::KillBlock(pc),
                    StructuredNode::CondExitBlock(pc) => StructuredNode::CondExitBlock(pc),
                    StructuredNode::CondKillBlock(pc) => StructuredNode::CondKillBlock(pc),
                    StructuredNode::IndirectBlock(pc) => StructuredNode::IndirectBlock(pc),
                    StructuredNode::Leave => StructuredNode::Leave,
                    StructuredNode::SetRoute(var, route) => StructuredNode::SetRoute(var, route),
                    _ => return None,
                }),
                Shape::If {
                    pc,
                    then_body,
                    else_body,
                } => {
                    let node = StructuredNode::If {
                        pc: *pc,
                        then_body: self.body(then_body, next)?,
                        else_body: self.body(else_body, next)?,
                    };
                    out.push(node);
                }
                Shape::IfRoute {
                    var,
                    route,
                    then_body,
                    else_body,
                } => {
                    let node = StructuredNode::IfRoute {
                        var: *var,
                        route: *route,
                        then_body: self.body(then_body, next)?,
                        else_body: self.body(else_body, next)?,
                    };
                    out.push(node);
                }
                Shape::Goto(to) => self.jump(*to, next, &mut out)?,
                Shape::Scope { next, body } if !self.looped.contains(next) => {
                    out.extend(self.body(body, Some(*next))?);
                }
                Shape::Scope { next, body } => {
                    self.enter(Some(*next), None);
                    let mut body = self.body(body, Some(*next))?;
                    body.push(StructuredNode::Break);
                    self.leave(body, true, Some(*next), &mut out)?;
                }
                Shape::Loop { header, body } => {
                    self.enter(next, Some(*header));
                    let body = self.body(body, Some(*header))?;
                    self.leave(body, false, next, &mut out)?;
                }
            }
        }
        Some(out)
    }

    fn enter(&mut self, on_break: Option<usize>, on_continue: Option<usize>) {
        self.frames.push(Frame {
            on_break,
            on_continue,
            breaks: false,
            crossing: BTreeSet::new(),
        });
    }

    /// Closes the innermost loop. The paths that go further out continue from here.
    fn leave(
        &mut self,
        body: Vec<StructuredNode>,
        ends_in_break: bool,
        next: Option<usize>,
        out: &mut Vec<StructuredNode>,
    ) -> Option<()> {
        let frame = self.frames.pop()?;
        if !frame.crossing.is_empty() {
            // An older trip may have left the name of the same block.
            out.push(StructuredNode::SetRoute(RouteVar::Exit, NO_ROUTE));
        }
        out.push(StructuredNode::Loop { body });
        let mut crossing = frame.crossing.into_iter().peekable();
        while let Some(to) = crossing.next() {
            let mut then_body = Vec::new();
            self.jump(to, next, &mut then_body)?;
            if crossing.peek().is_none() && !frame.breaks && !ends_in_break {
                out.extend(then_body);
            } else {
                out.push(StructuredNode::IfRoute {
                    var: RouteVar::Exit,
                    route: u32::try_from(to).ok()?,
                    then_body,
                    else_body: Vec::new(),
                });
            }
        }
        Some(())
    }

    fn jump(
        &mut self,
        to: usize,
        next: Option<usize>,
        out: &mut Vec<StructuredNode>,
    ) -> Option<()> {
        if next == Some(to) {
            return Some(());
        }
        let leads = |f: &Frame| f.on_break == Some(to) || f.on_continue == Some(to);
        let Some(found) = self.frames.iter().rposition(leads) else {
            self.unreached.insert(to);
            return Some(());
        };
        let inner = self.frames.get_mut(found.saturating_add(1)..)?;
        if inner.is_empty() {
            let frame = self.frames.get_mut(found)?;
            if frame.on_continue == Some(to) {
                out.push(StructuredNode::Continue);
            } else {
                frame.breaks = true;
                out.push(StructuredNode::Break);
            }
        } else {
            for frame in inner {
                frame.crossing.insert(to);
            }
            let route = u32::try_from(to).ok()?;
            out.push(StructuredNode::SetRoute(RouteVar::Exit, route));
            out.push(StructuredNode::Break);
        }
        Some(())
    }
}

/// Attempts to reconstruct a strictly-nested structured AST from basic-block terminators `terms`.
pub(crate) fn try_structurize(mut terms: Vec<CfgShapeTerm>) -> Option<Vec<StructuredNode>> {
    add_headers(&mut terms)?;
    let analysis = analyze_cfg(&terms)?;
    let builder = ShapeBuilder {
        terms: &terms,
        analysis: &analysis,
    };
    let shapes = builder.tree(0, 0)?;
    let mut first = JumpResolver::default();
    let nodes = first.body(&shapes, None)?;
    if first.unreached.is_empty() {
        return Some(nodes);
    }
    let mut second = JumpResolver {
        looped: first.unreached,
        ..JumpResolver::default()
    };
    let nodes = second.body(&shapes, None)?;
    second.unreached.is_empty().then_some(nodes)
}

#[cfg(test)]
#[expect(
    clippy::arithmetic_side_effects,
    reason = "unit tests count and index small synthetic graphs directly"
)]
mod tests {
    use super::*;

    /// Longest walk compared. Walks that loop end here.
    const MAX_TRACE: usize = 400;

    /// Deterministic decisions (`SplitMix64`).
    #[derive(Clone)]
    struct Decisions(u64);

    impl Decisions {
        fn next(&mut self, count: usize) -> usize {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            usize::try_from((z ^ (z >> 31)) % (count as u64)).unwrap()
        }
    }

    /// Blocks that the CFG runs for these decisions.
    fn walk_cfg(terms: &[CfgShapeTerm], mut decisions: Decisions) -> Vec<usize> {
        let mut trace = Vec::new();
        let mut at = 0u32;
        while trace.len() < MAX_TRACE {
            let block = at as usize;
            trace.push(block);
            at = match &terms[block] {
                CfgShapeTerm::Jump(to) => *to,
                CfgShapeTerm::Branch { true_pc, false_pc } if true_pc == false_pc => *true_pc,
                CfgShapeTerm::Branch { true_pc, false_pc } => {
                    [*true_pc, *false_pc][decisions.next(2)]
                }
                CfgShapeTerm::CondExit { fall_pc } | CfgShapeTerm::CondKill { fall_pc } => {
                    if decisions.next(2) == 0 {
                        return trace;
                    }
                    *fall_pc
                }
                CfgShapeTerm::Exit | CfgShapeTerm::Kill => return trace,
                CfgShapeTerm::Indirect(targets) => match decisions.next(targets.len() + 1) {
                    0 => return trace,
                    chosen => targets[chosen - 1].1,
                },
                CfgShapeTerm::Enter { .. } | CfgShapeTerm::Header(_) => {
                    panic!("a decoded graph has no routing blocks")
                }
            };
        }
        trace
    }

    #[derive(Debug, PartialEq, Eq)]
    enum Flow {
        Fall,
        Break,
        Continue,
        End,
    }

    struct Runner<'a> {
        terms: &'a [CfgShapeTerm],
        decisions: Decisions,
        trace: Vec<usize>,
        exit_route: Option<u32>,
        entry_route: Option<u32>,
        spins: usize,
    }

    impl Runner<'_> {
        fn visit(&mut self, block: usize) -> bool {
            if self.trace.len() < MAX_TRACE {
                self.trace.push(block);
            }
            self.trace.len() < MAX_TRACE
        }

        fn run(&mut self, nodes: &[StructuredNode]) -> Flow {
            for node in nodes {
                let flow = match node {
                    StructuredNode::Block(b) => {
                        if self.visit(*b) {
                            Flow::Fall
                        } else {
                            Flow::End
                        }
                    }
                    StructuredNode::ExitBlock(b) | StructuredNode::KillBlock(b) => {
                        self.visit(*b);
                        Flow::End
                    }
                    StructuredNode::CondExitBlock(b) | StructuredNode::CondKillBlock(b) => {
                        if self.visit(*b) && self.decisions.next(2) != 0 {
                            Flow::Fall
                        } else {
                            Flow::End
                        }
                    }
                    StructuredNode::IndirectBlock(b) => {
                        let CfgShapeTerm::Indirect(targets) = &self.terms[*b] else {
                            panic!("block {b} has no jump table");
                        };
                        if self.visit(*b) {
                            self.exit_route = Some(match self.decisions.next(targets.len() + 1) {
                                0 => NO_ROUTE,
                                chosen => targets[chosen - 1].0,
                            });
                            Flow::Fall
                        } else {
                            Flow::End
                        }
                    }
                    StructuredNode::If {
                        pc,
                        then_body,
                        else_body,
                    } => {
                        if self.visit(*pc) {
                            let taken = [then_body, else_body][self.decisions.next(2)];
                            self.run(taken)
                        } else {
                            Flow::End
                        }
                    }
                    StructuredNode::IfRoute {
                        var,
                        route,
                        then_body,
                        else_body,
                    } => {
                        let value = match var {
                            RouteVar::Exit => self.exit_route,
                            RouteVar::Entry => self.entry_route,
                        };
                        let same = value.expect("route read before it is set") == *route;
                        self.run(if same { then_body } else { else_body })
                    }
                    StructuredNode::SetRoute(var, route) => {
                        match var {
                            RouteVar::Exit => self.exit_route = Some(*route),
                            RouteVar::Entry => self.entry_route = Some(*route),
                        }
                        Flow::Fall
                    }
                    StructuredNode::Loop { body } => loop {
                        self.spins += 1;
                        assert!(self.spins < 100_000, "a loop runs no block");
                        match self.run(body) {
                            Flow::Fall | Flow::Continue => {}
                            Flow::Break => break Flow::Fall,
                            Flow::End => break Flow::End,
                        }
                    },
                    StructuredNode::Continue => Flow::Continue,
                    StructuredNode::Break => Flow::Break,
                    StructuredNode::Leave => Flow::End,
                };
                if flow != Flow::Fall {
                    return flow;
                }
            }
            Flow::Fall
        }
    }

    /// Structures `terms` and checks that the result runs the blocks that the CFG does.
    fn assert_same_walks(terms: &[CfgShapeTerm]) {
        let nodes =
            try_structurize(terms.to_vec()).unwrap_or_else(|| panic!("not structured: {terms:?}"));
        for seed in 0..64 {
            let mut runner = Runner {
                terms,
                decisions: Decisions(seed),
                trace: Vec::new(),
                exit_route: None,
                entry_route: None,
                spins: 0,
            };
            let flow = runner.run(&nodes);
            assert_eq!(
                runner.trace,
                walk_cfg(terms, Decisions(seed)),
                "seed {seed} of {terms:?}\n{nodes:#?}"
            );
            assert_eq!(flow, Flow::End, "{terms:?} runs past the end: {nodes:#?}");
        }
    }

    const fn branch(true_pc: u32, false_pc: u32) -> CfgShapeTerm {
        CfgShapeTerm::Branch { true_pc, false_pc }
    }

    use CfgShapeTerm::{Exit, Jump, Kill};

    fn count(nodes: &[StructuredNode], wanted: &dyn Fn(&StructuredNode) -> bool) -> usize {
        nodes
            .iter()
            .map(|node| {
                let inner = match node {
                    StructuredNode::If {
                        then_body,
                        else_body,
                        ..
                    }
                    | StructuredNode::IfRoute {
                        then_body,
                        else_body,
                        ..
                    } => count(then_body, wanted) + count(else_body, wanted),
                    StructuredNode::Loop { body } => count(body, wanted),
                    _ => 0,
                };
                inner + usize::from(wanted(node))
            })
            .sum()
    }

    #[test]
    fn plain_diamonds_and_loops_need_no_variable() {
        for terms in [
            vec![branch(1, 2), Jump(3), Jump(3), Exit],
            // A loop that tests at its end, then one that tests at its start.
            vec![Jump(1), branch(1, 2), Exit],
            vec![Jump(1), branch(2, 3), Jump(1), Exit],
        ] {
            assert_same_walks(&terms);
            let nodes = try_structurize(terms).unwrap();
            let routes = count(&nodes, &|n| {
                matches!(
                    n,
                    StructuredNode::SetRoute(..) | StructuredNode::IfRoute { .. }
                )
            });
            assert_eq!(routes, 0, "{nodes:#?}");
        }
    }

    #[test]
    fn jumps_over_code_and_loops_with_several_exits_keep_their_walks() {
        // Both arms of the first branch share block 4, which block 3 skips.
        assert_same_walks(&[branch(1, 2), branch(3, 4), Jump(4), Jump(5), Jump(5), Exit]);
        // A loop with three ways out, two of them to different code.
        assert_same_walks(&[
            Jump(1),
            branch(2, 5),
            branch(3, 6),
            CfgShapeTerm::CondExit { fall_pc: 4 },
            branch(1, 6),
            Jump(6),
            Exit,
        ]);
    }

    #[test]
    fn a_jump_out_of_two_loops_at_once_keeps_its_walk() {
        // Block 3 is in the inner loop (2, 3, 4) and goes past the outer one (1..=5) to 7.
        assert_same_walks(&[
            Jump(1),
            branch(2, 6),
            Jump(3),
            branch(4, 7),
            branch(2, 5),
            Jump(1),
            Exit,
            Kill,
        ]);
    }

    #[test]
    fn a_jump_table_keeps_its_walks() {
        let table =
            |targets: &[u32]| CfgShapeTerm::Indirect(targets.iter().map(|&to| (to, to)).collect());
        // Two entries share a target and one falls into the next.
        assert_same_walks(&[table(&[1, 2, 2, 3]), Jump(4), Jump(3), Jump(4), Exit]);
        // The table is in a loop that one entry repeats and another one leaves.
        assert_same_walks(&[Jump(1), table(&[1, 2, 3]), Jump(1), Exit]);
    }

    #[test]
    fn a_loop_entered_at_two_blocks_gets_a_header() {
        // 1 and 2 jump to each other, and 0 to both.
        assert_same_walks(&[branch(1, 2), branch(2, 3), branch(1, 3), Exit]);
        // The same around a loop of its own, inside another loop.
        assert_same_walks(&[
            Jump(1),
            branch(2, 3),
            branch(3, 5),
            branch(3, 4),
            branch(2, 6),
            Jump(1),
            Exit,
        ]);
    }

    #[test]
    fn a_long_program_is_no_deep_one() {
        let diamonds = u32::try_from(MAX_STRUCTURIZE_DEPTH * 3).unwrap();
        let mut terms = Vec::new();
        for at in (0..diamonds * 3).step_by(3) {
            terms.extend([branch(at + 1, at + 2), Jump(at + 3), Jump(at + 3)]);
        }
        terms.push(Exit);
        assert_same_walks(&terms);
    }

    #[test]
    fn nesting_past_the_limit_is_refused() {
        // Each block chooses between the next one and an end of its own.
        let depth = u32::try_from(MAX_STRUCTURIZE_DEPTH * 2).unwrap();
        let mut terms: Vec<_> = (0..depth)
            .map(|at| branch(at + 1, depth + 1 + at))
            .collect();
        terms.push(Exit);
        terms.extend((0..depth).map(|_| Exit));
        assert_eq!(try_structurize(terms), None);
    }

    #[test]
    fn random_graphs_keep_their_walks() {
        for seed in 0..1500u64 {
            let mut random = Decisions(seed << 32);
            let blocks = 3 + random.next(10);
            let to = |random: &mut Decisions| u32::try_from(1 + random.next(blocks - 1)).unwrap();
            let mut terms: Vec<_> = (1..blocks)
                .map(|_| match random.next(8) {
                    0 | 1 => Jump(to(&mut random)),
                    2..=5 => branch(to(&mut random), to(&mut random)),
                    6 => CfgShapeTerm::CondExit {
                        fall_pc: to(&mut random),
                    },
                    _ => CfgShapeTerm::Indirect(
                        (0..3).map(|_| to(&mut random)).map(|pc| (pc, pc)).collect(),
                    ),
                })
                .collect();
            terms.push(Exit);
            assert_same_walks(&terms);
        }
    }
}
