//! Which constant-buffer pointer or handle a register comes from, followed across basic blocks.
//!
//! A shader with loops keeps registers in function-scope locals, so the SSA walk stops at the block
//! boundary: a pointer loaded before a loop and used inside it has no visible origin. This forward
//! data-flow pass answers it. The program is lowered once to learn what each block leaves in each
//! register, the answers are propagated to a fixed point, and the second lowering starts every block
//! knowing its origins.

use std::cmp::Ordering;
use std::collections::{BTreeMap, VecDeque};

use crate::frontend::maxwell::lower::{preds_provably_equal, preds_provably_opposite};
use crate::ir::{CmpOp, Inst, IrProgram, LocalId, SsboBinding, ValueId};

const MAX_EXPR_DEPTH: usize = 12;

fn is_zero_or_carry(
    program: &IrProgram,
    value: ValueId,
    simplify: &dyn Fn(ValueId) -> ValueId,
) -> bool {
    let inst_of = |id| program.get_inst(simplify(id)).map(|n| &n.inst);
    match inst_of(value) {
        Some(Inst::ConstU32(0)) => true,
        Some(&Inst::Select {
            cond,
            if_true,
            if_false,
            ..
        }) => {
            matches!(inst_of(if_true), Some(Inst::ConstU32(1)))
                && matches!(inst_of(if_false), Some(Inst::ConstU32(0)))
                && matches!(
                    inst_of(cond),
                    // A constant is the flag as the shader starts, before any sum has set it.
                    Some(
                        Inst::ConstBool(_)
                            | Inst::CmpU32 {
                                op: CmpOp::Lt,
                                signed: false,
                                ..
                            }
                    )
                )
        }
        _ => false,
    }
}

/// Byte range of constant buffer 0 where NVN keeps its storage buffer descriptors, 16 bytes each
/// (`Vibeden` `global_memory_to_storage_buffer_pass.cpp`).
const NVN_DESCRIPTORS: std::ops::Range<u32> = 0x110..0x610;

/// A 32-bit word of a constant buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct CbufWord {
    pub(super) binding: u32,
    pub(super) byte_offset: u32,
}

/// Marks the buffers whose address comes from a descriptor that also holds their size.
pub(crate) fn mark_sized_buffers(ssbos: &mut [SsboBinding]) {
    for ssbo in ssbos {
        let word = CbufWord {
            binding: ssbo.cbuf_binding,
            byte_offset: ssbo.cbuf_byte_offset,
        };
        ssbo.size_follows = word.is_nvn_descriptor();
    }
}

impl CbufWord {
    pub(super) fn is_nvn_descriptor(self) -> bool {
        self.binding == 0
            && NVN_DESCRIPTORS.contains(&self.byte_offset)
            && self.byte_offset & 8 == 0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum RegOrigin {
    /// The value is this word.
    Exact(CbufWord),
    /// The value is this word plus something computed at run time.
    Based(CbufWord),
    /// The value is the bitwise OR of two different words of one constant buffer.
    Pair(CbufWord, CbufWord),
}

impl RegOrigin {
    pub(super) const fn word(self) -> CbufWord {
        match self {
            Self::Exact(word) | Self::Based(word) | Self::Pair(word, _) => word,
        }
    }
}

/// Origins of the registers on entry to one block.
pub(super) type EntryOrigins = BTreeMap<u8, RegOrigin>;

/// What a block leaves in a register, in terms of the registers it was entered with.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum OriginExpr {
    Unrelated,
    Word(CbufWord),
    Register(u8),
    Sum(Box<OriginExpr>, Box<OriginExpr>),
    Joined(Box<OriginExpr>, Box<OriginExpr>),
    Either(Box<OriginExpr>, Box<OriginExpr>),
}

impl OriginExpr {
    /// Describes `value`, resolving loads of register locals through `reg_of`. `simplify` may replace
    /// a value by an equivalent one before it is looked at.
    pub(super) fn of(
        program: &IrProgram,
        value: ValueId,
        reg_of: &dyn Fn(LocalId) -> Option<u8>,
        simplify: &dyn Fn(ValueId) -> ValueId,
    ) -> Self {
        Self::on_path(program, value, reg_of, simplify, &[])
    }

    /// `path` has one step per value walked through: the predicate that must hold, or not hold, for
    /// the walk to matter. Instructions under one predicate build a pointer in steps, and the value
    /// a step leaves when the predicate fails is not what the next step under it reads.
    fn on_path(
        program: &IrProgram,
        value: ValueId,
        reg_of: &dyn Fn(LocalId) -> Option<u8>,
        simplify: &dyn Fn(ValueId) -> ValueId,
        path: &[Option<(ValueId, bool)>],
    ) -> Self {
        if path.len() >= MAX_EXPR_DEPTH {
            return Self::Unrelated;
        }
        let step = |id, given| {
            let path: Vec<_> = path.iter().copied().chain([given]).collect();
            Box::new(Self::on_path(program, id, reg_of, simplify, &path))
        };
        let sub = |id| step(id, None);
        let value = simplify(value);
        if let Some(&Inst::Select {
            cond,
            if_true,
            if_false,
            ..
        }) = program.get_inst(value).map(|n| &n.inst)
        {
            for &(known, holds) in path.iter().flatten() {
                if preds_provably_equal(program, cond, known) {
                    return *sub(if holds { if_true } else { if_false });
                }
                if preds_provably_opposite(program, cond, known) {
                    return *sub(if holds { if_false } else { if_true });
                }
            }
        }
        match program.get_inst(value).map(|n| &n.inst) {
            Some(&Inst::LoadCbuf {
                binding,
                byte_offset,
            }) => Self::Word(CbufWord {
                binding,
                byte_offset,
            }),
            Some(&Inst::LoadLocal(local)) => reg_of(local).map_or(Self::Unrelated, Self::Register),
            Some(&(Inst::BitcastU32ToF32(src) | Inst::BitcastF32ToU32(src))) => *sub(src),
            Some(&Inst::IAdd(a, b)) => {
                if is_zero_or_carry(program, a, simplify) {
                    *sub(b)
                } else if is_zero_or_carry(program, b, simplify) {
                    *sub(a)
                } else {
                    match (*sub(a), *sub(b)) {
                        (Self::Unrelated, Self::Unrelated) => Self::Unrelated,
                        (lhs, rhs) => Self::Sum(Box::new(lhs), Box::new(rhs)),
                    }
                }
            }
            Some(&Inst::BitOr(a, b)) => match (*sub(a), *sub(b)) {
                (Self::Unrelated, _) | (_, Self::Unrelated) => Self::Unrelated,
                (a, b) => Self::Joined(Box::new(a), Box::new(b)),
            },
            Some(&Inst::Select {
                cond,
                if_true,
                if_false,
                ..
            }) => match (
                *step(if_true, Some((cond, true))),
                *step(if_false, Some((cond, false))),
            ) {
                (Self::Unrelated, Self::Unrelated) => Self::Unrelated,
                (a, b) => Self::Either(Box::new(a), Box::new(b)),
            },
            _ => Self::Unrelated,
        }
    }

    /// Origin of the described value given the origins on entry.
    pub(super) fn resolve(&self, entry: &EntryOrigins) -> Option<RegOrigin> {
        self.eval(&|reg| entry.get(&reg).copied().map_or(Fact::None, Fact::Known))
            .known()
    }

    fn eval(&self, entry: &dyn Fn(u8) -> Fact) -> Fact {
        match self {
            Self::Unrelated => Fact::None,
            Self::Word(word) => Fact::Known(RegOrigin::Exact(*word)),
            Self::Register(reg) => entry(*reg),
            Self::Sum(a, b) => match (a.eval(entry), b.eval(entry)) {
                (Fact::Unvisited, _) | (_, Fact::Unvisited) => Fact::Unvisited,
                (Fact::None, Fact::None) => Fact::None,
                (Fact::Known(one), Fact::None) | (Fact::None, Fact::Known(one)) => {
                    Fact::Known(RegOrigin::Based(one.word()))
                }
                // An index can come from a constant buffer too: only the descriptor is the pointer.
                (Fact::Known(a), Fact::Known(b)) => {
                    match (a.word().is_nvn_descriptor(), b.word().is_nvn_descriptor()) {
                        (true, false) => Fact::Known(RegOrigin::Based(a.word())),
                        (false, true) => Fact::Known(RegOrigin::Based(b.word())),
                        _ => Fact::None,
                    }
                }
            },
            Self::Joined(a, b) => match (a.eval(entry), b.eval(entry)) {
                (Fact::Unvisited, _) | (_, Fact::Unvisited) => Fact::Unvisited,
                (Fact::Known(RegOrigin::Exact(a)), Fact::Known(RegOrigin::Exact(b)))
                    if a.binding == b.binding =>
                {
                    Fact::Known(match a.byte_offset.cmp(&b.byte_offset) {
                        Ordering::Less => RegOrigin::Pair(a, b),
                        Ordering::Equal => RegOrigin::Exact(a),
                        Ordering::Greater => RegOrigin::Pair(b, a),
                    })
                }
                _ => Fact::None,
            },
            Self::Either(a, b) => a.eval(entry).meet(b.eval(entry)),
        }
    }
}

/// Lattice of the data-flow pass: every step moves down, so it ends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Fact {
    Unvisited,
    Known(RegOrigin),
    None,
}

impl Fact {
    fn meet(self, other: Self) -> Self {
        match (self, other) {
            (Self::Unvisited, x) | (x, Self::Unvisited) => x,
            (Self::Known(a), Self::Known(b)) if a == b => self,
            (Self::Known(a), Self::Known(b)) if a.word() == b.word() => {
                Self::Known(RegOrigin::Based(a.word()))
            }
            _ => Self::None,
        }
    }

    const fn known(self) -> Option<RegOrigin> {
        match self {
            Self::Known(origin) => Some(origin),
            Self::Unvisited | Self::None => None,
        }
    }
}

/// One basic block: the registers it touched and where it can go.
#[derive(Debug, Default)]
pub(super) struct BlockFlow {
    pub(super) exits: BTreeMap<u8, OriginExpr>,
    pub(super) successors: Vec<u32>,
}

/// Propagates origins from block 0, where nothing is known, until nothing changes.
pub(super) fn solve(blocks: &[BlockFlow]) -> Vec<EntryOrigins> {
    let mut entry = vec![[Fact::Unvisited; 256]; blocks.len()];
    if let Some(first) = entry.first_mut() {
        *first = [Fact::None; 256];
    }
    let mut queue = VecDeque::from([0_usize]);
    while let Some(idx) = queue.pop_front() {
        let (Some(block), Some(state)) = (blocks.get(idx), entry.get(idx).copied()) else {
            continue;
        };
        let at_entry = |reg: u8| state.get(usize::from(reg)).copied().unwrap_or(Fact::None);
        let mut exit = state;
        for (&reg, expr) in &block.exits {
            if let Some(slot) = exit.get_mut(usize::from(reg)) {
                *slot = expr.eval(&at_entry);
            }
        }
        for &succ in &block.successors {
            let succ = usize::try_from(succ).unwrap_or(usize::MAX);
            let Some(target) = entry.get_mut(succ) else {
                continue;
            };
            let mut changed = false;
            for (slot, fact) in target.iter_mut().zip(exit) {
                let met = slot.meet(fact);
                changed |= met != *slot;
                *slot = met;
            }
            if changed && !queue.contains(&succ) {
                queue.push_back(succ);
            }
        }
    }
    entry
        .iter()
        .map(|facts| {
            (0..=u8::MAX)
                .zip(facts)
                .filter_map(|(reg, fact)| fact.known().map(|origin| (reg, origin)))
                .collect()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::{BTreeMap, BlockFlow, CbufWord, OriginExpr, RegOrigin, mark_sized_buffers, solve};

    const LO: CbufWord = CbufWord {
        binding: 0,
        byte_offset: 0x310,
    };
    const INDEX: CbufWord = CbufWord {
        binding: 2,
        byte_offset: 0x40,
    };

    fn block(exits: &[(u8, OriginExpr)], successors: &[u32]) -> BlockFlow {
        BlockFlow {
            exits: exits.iter().cloned().collect(),
            successors: successors.to_vec(),
        }
    }

    fn sum(a: OriginExpr, b: OriginExpr) -> OriginExpr {
        OriginExpr::Sum(Box::new(a), Box::new(b))
    }

    #[test]
    fn origins_cross_blocks_loops_and_disagreements() {
        use OriginExpr::{Register, Unrelated, Word};
        // 0 -> 1 <-> 2, 1 -> 3. R1 is a pointer the loop advances, R2 one it leaves alone, R3 differs
        // between the two ways into block 1, R4 is an index that also lives in a constant buffer.
        let blocks = [
            block(
                &[
                    (1, Word(LO)),
                    (2, Word(LO)),
                    (3, Word(LO)),
                    (4, Word(INDEX)),
                ],
                &[1],
            ),
            block(&[(5, sum(Register(4), Register(2)))], &[2, 3]),
            block(&[(1, sum(Register(1), Unrelated)), (3, Word(INDEX))], &[1]),
            block(&[], &[]),
        ];
        let entry = solve(&blocks);
        assert!(entry[0].is_empty());
        for at in [1, 2, 3] {
            assert_eq!(entry[at].get(&1), Some(&RegOrigin::Based(LO)), "block {at}");
            assert_eq!(entry[at].get(&2), Some(&RegOrigin::Exact(LO)), "block {at}");
            assert_eq!(entry[at].get(&3), None, "block {at}");
        }
        assert_eq!(entry[3].get(&5), Some(&RegOrigin::Based(LO)));
    }

    #[test]
    fn only_a_descriptor_of_the_driver_holds_a_size() {
        use crate::ir::{SsboBinding, SsboWriteExtent};
        let sized = |cbuf_binding, cbuf_byte_offset| {
            let mut ssbo = [SsboBinding {
                binding: 0,
                cbuf_binding,
                cbuf_byte_offset,
                writable: false,
                min_byte_range: 4,
                write_extent: SsboWriteExtent::default(),
                array: None,
                size_follows: false,
            }];
            mark_sized_buffers(&mut ssbo);
            ssbo[0].size_follows
        };
        assert!(sized(0, 0x310));
        assert!(!sized(0, 0x318));
        assert!(!sized(0, 0x100));
        assert!(!sized(2, 0x310));
    }

    #[test]
    fn steps_under_one_predicate_are_read_as_one() {
        use crate::ShaderStage;
        use crate::ir::{Inst, IrProgram, IrType, ValueId};

        let mut prog = IrProgram::new(ShaderStage::Fragment);
        let block = prog.new_block();
        let mut u32s = |inst| prog.emit(block, Some(IrType::U32), inst);
        let pointer = u32s(Inst::LoadCbuf {
            binding: LO.binding,
            byte_offset: LO.byte_offset,
        });
        let index = u32s(Inst::ConstU32(64));
        let junk = u32s(Inst::ConstU32(7));
        let moved = u32s(Inst::IAdd(pointer, index));
        let [p, q] = [true, false].map(|b| prog.emit(block, Some(IrType::U1), Inst::ConstBool(b)));
        let p = prog.emit(block, Some(IrType::U1), Inst::LogicalAnd(p, q));
        let q = prog.emit(block, Some(IrType::U1), Inst::LogicalOr(p, q));
        let not_p = prog.emit(block, Some(IrType::U1), Inst::LogicalNot(p));
        let mut either = |cond, if_true, if_false| {
            let select = Inst::Select {
                ty: IrType::U32,
                cond,
                if_true,
                if_false,
            };
            prog.emit(block, Some(IrType::U32), select)
        };
        // `@P0 IADD R1 = pointer + index; @P0 MOV R0 = R1`, with R0 the pointer before.
        let cases: [(ValueId, ValueId, bool); 4] = [
            (p, p, true),
            (not_p, p, false),
            (p, q, false),
            (not_p, not_p, true),
        ];
        let read = cases.map(|(outer, inner, known)| {
            let step = either(inner, moved, junk);
            (either(outer, step, pointer), known)
        });
        let otherwise = either(p, junk, moved);
        let otherwise = either(p, pointer, otherwise);
        for (value, known) in read.into_iter().chain([(otherwise, true)]) {
            let origin = OriginExpr::of(&prog, value, &|_| None, &|id| id);
            assert_eq!(
                origin.resolve(&BTreeMap::new()),
                known.then_some(RegOrigin::Based(LO))
            );
        }
    }

    #[test]
    fn origin_expr_bitcast_and_is_zero_or_carry() {
        use crate::ShaderStage;
        use crate::ir::{CmpOp, Inst, IrProgram, IrType, LocalId};

        let mut prog = IrProgram::new(ShaderStage::Fragment);
        let blk = prog.new_block();
        let l1 = prog.new_local(IrType::U32);
        let l2 = prog.new_local(IrType::U32);
        let r1 = prog.emit(blk, Some(IrType::U32), Inst::LoadLocal(l1));
        let r2 = prog.emit(blk, Some(IrType::U32), Inst::LoadLocal(l2));
        let bitcast = prog.emit(blk, Some(IrType::F32), Inst::BitcastU32ToF32(r1));
        let c0 = prog.emit(blk, Some(IrType::U32), Inst::ConstU32(0));
        let c1 = prog.emit(blk, Some(IrType::U32), Inst::ConstU32(1));
        let c2 = prog.emit(blk, Some(IrType::U32), Inst::ConstU32(2));
        let lt_cond = prog.emit(
            blk,
            Some(IrType::U1),
            Inst::CmpU32 {
                op: CmpOp::Lt,
                lhs: r1,
                rhs: r2,
                signed: false,
            },
        );
        let eq_cond = prog.emit(
            blk,
            Some(IrType::U1),
            Inst::CmpU32 {
                op: CmpOp::Eq,
                lhs: r1,
                rhs: r2,
                signed: false,
            },
        );
        let carry = prog.emit(
            blk,
            Some(IrType::U32),
            Inst::Select {
                ty: IrType::U32,
                cond: lt_cond,
                if_true: c1,
                if_false: c0,
            },
        );
        let bad_cmp = prog.emit(
            blk,
            Some(IrType::U32),
            Inst::Select {
                ty: IrType::U32,
                cond: eq_cond,
                if_true: c1,
                if_false: c0,
            },
        );
        let bad_val = prog.emit(
            blk,
            Some(IrType::U32),
            Inst::Select {
                ty: IrType::U32,
                cond: lt_cond,
                if_true: c2,
                if_false: c0,
            },
        );
        let flag = prog.emit(blk, Some(IrType::U1), Inst::ConstBool(false));
        let first_carry = prog.emit(
            blk,
            Some(IrType::U32),
            Inst::Select {
                ty: IrType::U32,
                cond: flag,
                if_true: c1,
                if_false: c0,
            },
        );
        let add_first_carry = prog.emit(blk, Some(IrType::U32), Inst::IAdd(r1, first_carry));
        let add_zero = prog.emit(blk, Some(IrType::U32), Inst::IAdd(bitcast, c0));
        let add_carry = prog.emit(blk, Some(IrType::U32), Inst::IAdd(r1, carry));
        let add_bad_cmp = prog.emit(blk, Some(IrType::U32), Inst::IAdd(r1, bad_cmp));
        let add_bad_val = prog.emit(blk, Some(IrType::U32), Inst::IAdd(r1, bad_val));

        let reg_of = |l: LocalId| (l == l1).then_some(1u8);
        let id = |v| v;
        assert_eq!(
            OriginExpr::of(&prog, add_zero, &reg_of, &id),
            OriginExpr::Register(1)
        );
        for sum in [add_carry, add_first_carry] {
            assert_eq!(
                OriginExpr::of(&prog, sum, &reg_of, &id),
                OriginExpr::Register(1)
            );
        }
        assert_eq!(
            OriginExpr::of(&prog, add_bad_cmp, &reg_of, &id),
            OriginExpr::Sum(
                Box::new(OriginExpr::Register(1)),
                Box::new(OriginExpr::Unrelated)
            )
        );
        assert_eq!(
            OriginExpr::of(&prog, add_bad_val, &reg_of, &id),
            OriginExpr::Sum(
                Box::new(OriginExpr::Register(1)),
                Box::new(OriginExpr::Unrelated)
            )
        );
    }
}
