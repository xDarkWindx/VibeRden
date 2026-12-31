//! Global memory through one of two pointers, chosen by a condition.
//!
//! The program writes one pointer to a register under a condition and the other one under the
//! opposite condition. The two are then an array of pointers with a known element for each access
//! (`lower_ptr_array`), so both buffers are bound.

use std::ops::Not;

use crate::frontend::ampere::lower::{AmpereLowerCtx, CbufOrigin};
use crate::frontend::ampere::lower_ptr_array::ElementPointer;
use crate::ir::{CmpOp, Inst, PointerArray, ValueId, low_word_location, split_table_entry};

/// Most instructions followed to simplify a condition.
const MAX_TRUTH_STEPS: u32 = 256;

/// What a condition depends on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Truth {
    Known(bool),
    /// Holds when the value of `on` is `is`.
    When {
        on: ValueId,
        is: bool,
    },
}

impl Not for Truth {
    type Output = Self;

    fn not(self) -> Self {
        match self {
            Self::Known(known) => Self::Known(!known),
            Self::When { on, is } => Self::When { on, is: !is },
        }
    }
}

impl Truth {
    /// `None` when the result depends on more than one value.
    fn and(self, other: Self) -> Option<Self> {
        match (self, other) {
            (Self::Known(true), rest) | (rest, Self::Known(true)) => Some(rest),
            (Self::Known(false), _) | (_, Self::Known(false)) => Some(Self::Known(false)),
            (a, b) if a == b => Some(a),
            (a, b) if a == !b => Some(Self::Known(false)),
            _ => None,
        }
    }
}

/// A pointer that a register holds only while a condition does.
#[derive(Debug, Clone, Copy)]
pub(super) struct GuardedPointer {
    truth: Truth,
    origin: CbufOrigin,
}

/// Location that holds for both pointers: their own, or an array that has them as elements.
fn join_locations(a: u32, b: u32) -> Option<u32> {
    if a == b {
        return Some(a);
    }
    let ((holder_a, entry_a), (holder_b, entry_b)) = (split_table_entry(a), split_table_entry(b));
    if entry_a != entry_b {
        return None;
    }
    PointerArray {
        first: holder_a.min(holder_b),
        stride: holder_a.abs_diff(holder_b),
        entry: entry_a,
    }
    .pack()
}

impl AmpereLowerCtx<'_> {
    pub(super) fn truth(&self, value: ValueId) -> Truth {
        fn follow(ctx: &AmpereLowerCtx<'_>, value: ValueId, steps: &mut u32) -> Truth {
            let itself = Truth::When {
                on: value,
                is: true,
            };
            let Some(left) = steps.checked_sub(1) else {
                return itself;
            };
            *steps = left;
            let inst = |v: ValueId| ctx.program.get_inst(v).map(|node| &node.inst);
            match inst(value) {
                Some(&Inst::ConstBool(known)) => Truth::Known(known),
                Some(&Inst::LogicalNot(a)) => !follow(ctx, a, steps),
                Some(&Inst::LogicalAnd(a, b)) => follow(ctx, a, steps)
                    .and(follow(ctx, b, steps))
                    .unwrap_or(itself),
                Some(&Inst::LogicalOr(a, b)) => (!follow(ctx, a, steps))
                    .and(!follow(ctx, b, steps))
                    .map_or(itself, Truth::not),
                _ => itself,
            }
        }
        follow(self, value, &mut MAX_TRUTH_STEPS.clone())
    }

    /// What the condition of a write depends on, and whether every lane writes once one lane has it
    /// (`R2UR`).
    fn write_truth(&self, cond: ValueId) -> (Truth, bool) {
        let inst = |v: ValueId| self.program.get_inst(v).map(|node| &node.inst);
        if let Some(&Inst::CmpU32 {
            op: CmpOp::Ne,
            lhs,
            rhs,
            ..
        }) = inst(cond)
            && let Some(Inst::ConstU32(0)) = inst(rhs)
            && let Some(&Inst::SubgroupBallot { pred }) = inst(lhs)
        {
            return (self.truth(pred), true);
        }
        (self.truth(cond), false)
    }

    /// Origin of a register that was written under the condition of the current instruction.
    pub(super) fn guarded_pointer_origin(&self, key: (bool, u8)) -> Option<CbufOrigin> {
        let pointers = self.guarded_pointers.get(&key)?;
        let truth = self.truth(self.cur_condition?);
        let pointer = pointers.iter().find(|pointer| pointer.truth == truth)?;
        Some(pointer.origin)
    }

    /// Follows the pointer that `val`, from `origin`, puts in a register under the condition
    /// `kept.0`; the register held `kept.1` before and ends up with `written`.
    ///
    /// Returns the origin of `written` when it is a pointer whatever the condition is.
    pub(super) fn join_guarded_pointer(
        &mut self,
        key: (bool, u8),
        origin: Option<CbufOrigin>,
        val: ValueId,
        kept: Option<(ValueId, ValueId)>,
        written: ValueId,
    ) -> Option<CbufOrigin> {
        let previous = self.guarded_pointers.remove(&key).unwrap_or_default();
        let (cond, old) = kept?;
        let (truth, all_lanes) = self.write_truth(cond);
        // This write leaves only what the register holds under the opposite condition.
        let other = previous.into_iter().find(|p| p.truth == !truth);
        let pointer = origin
            .filter(|o| matches!(o, CbufOrigin::Exact { .. }))
            .filter(|o| !o.is_index() && !o.is_pointer_array())
            .map(|origin| GuardedPointer { truth, origin });
        let joined = other.zip(pointer).and_then(|(other, pointer)| {
            self.join(key, other.origin, pointer.origin, (cond, val, old), written)
        });
        let other = other.filter(|_| !all_lanes);
        let pointers: Vec<_> = other.into_iter().chain(pointer).collect();
        if !pointers.is_empty() {
            self.guarded_pointers.insert(key, pointers);
        }
        joined
    }

    /// Follows the only pointer that a register was ever given, by a write under a guard. `before`
    /// is what the register held whatever the guard is.
    ///
    /// A pointer can be computed under one predicate, copied under a second one and used under a
    /// third, all copies of the same condition. While every pointer written to the register has
    /// the same base, that base is the only valid one for whoever reads it predicated.
    pub(super) fn track_sole_pointer(
        &mut self,
        key: (bool, u8),
        before: Option<CbufOrigin>,
        origin: Option<CbufOrigin>,
    ) {
        // The high word of an address is no base: what the register held before was another value,
        // not another pointer.
        let is_base = |o: &CbufOrigin| !o.is_index() && low_word_location(o.base().1).is_none();
        let previous = self.sole_guarded_origins.remove(&key).filter(is_base);
        let Some(origin) = origin.filter(|_| !before.as_ref().is_some_and(is_base)) else {
            return;
        };
        let sole = match previous {
            None => origin,
            Some(previous) if previous == origin => origin,
            Some(previous) if previous.base() == origin.base() => {
                let (bank, byte_offset) = origin.base();
                CbufOrigin::Based { bank, byte_offset }
            }
            Some(_) => return,
        };
        self.sole_guarded_origins.insert(key, sole);
    }

    fn join(
        &mut self,
        key: (bool, u8),
        previous: CbufOrigin,
        origin: CbufOrigin,
        (cond, val, old): (ValueId, ValueId, ValueId),
        written: ValueId,
    ) -> Option<CbufOrigin> {
        let ((old_bank, old_location), (bank, location)) = (previous.base(), origin.base());
        if old_bank != bank {
            return None;
        }
        let joined = CbufOrigin::Exact {
            bank,
            byte_offset: join_locations(old_location, location)?,
        };
        if !joined.is_pointer_array() {
            return Some(joined);
        }
        let (_, entry) = split_table_entry(location);
        let pointer = if low_word_location(entry.unwrap_or(location)).is_some() {
            // The high word belongs to the same element as the low word next to it.
            let (uniform, reg) = key;
            let low = if uniform {
                self.read_ur(reg.checked_sub(1)?)
            } else {
                self.read_u32(reg.checked_sub(1)?)
            };
            self.element_pointers.get(&low).copied()?
        } else {
            let element = self.const_u32(split_table_entry(location).0);
            let old_element = self.const_u32(split_table_entry(old_location).0);
            ElementPointer {
                element: self.select_u32(cond, element, old_element),
                base_lo: self.select_u32(cond, val, old),
            }
        };
        self.set_element(key, written, pointer);
        Some(joined)
    }
}
