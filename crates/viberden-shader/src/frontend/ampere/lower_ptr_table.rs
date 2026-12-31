//! Global memory through a pointer that an Ampere program loaded from a table in memory
//! ([`PointerTable`]), matching `frontend/maxwell/lower_ptr_table.rs`.

use crate::frontend::ampere::lower::AmpereLowerCtx;
use crate::frontend::ampere::lower_ptr_array::GlobalAddress;
use crate::frontend::scaled_index::scaled_index;
use crate::ir::{
    CmpOp, Inst, IrType, PointerArray, PointerTable, TablePart, ValueId, split_table_entry,
};

/// Deepest address expression followed to the load it starts from.
const MAX_ADDRESS_DEPTH: u32 = 6;

/// Deepest guard/bitcast unwrap chain.
const MAX_GUARD_UNWRAP: u32 = 16;

/// An offset past the end of every buffer that can be bound, wherever an access adds to it.
const OUTSIDE: u32 = 0x8000_0000;

/// Driver constant buffer bank that holds sized SSBO descriptors (16 bytes each).
const DRIVER_BANK: u32 = 0;

/// A word that the program loaded from a storage buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct LoadedWord {
    binding: u32,
    location: u32,
    byte_offset: ValueId,
}

impl AmpereLowerCtx<'_> {
    /// Unwraps redundant float/u32 bitcast pairs and predicated `Select` nodes whose condition
    /// matches or opposes `guard`.
    pub(super) fn resolve_u32_under_guard(
        &self,
        mut val: ValueId,
        guard: Option<ValueId>,
    ) -> ValueId {
        let guard_truth = guard.map(|g| self.truth(g));
        for _ in 0..MAX_GUARD_UNWRAP {
            let next = match self.program.get_inst(val).map(|n| &n.inst) {
                Some(Inst::BitcastF32ToU32(inner)) => {
                    match self.program.get_inst(*inner).map(|n| &n.inst) {
                        Some(Inst::BitcastU32ToF32(orig)) => Some(*orig),
                        _ => None,
                    }
                }
                Some(&Inst::Select {
                    cond,
                    if_true,
                    if_false,
                    ..
                }) => {
                    if if_true == if_false {
                        Some(if_true)
                    } else if let Some(gt) = guard_truth {
                        let ct = self.truth(cond);
                        if ct == gt {
                            Some(if_true)
                        } else if ct == !gt {
                            Some(if_false)
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                }
                _ => None,
            };
            if let Some(n) = next {
                val = n;
            } else {
                break;
            }
        }
        val
    }

    /// Returns `true` when `val` is a 0/1 carry-in produced by a 32-bit addition (`IADD3`/`LEA`/`IMAD`).
    fn is_carry_term(&self, val: ValueId, guard: Option<ValueId>) -> bool {
        let inst_of = |id| {
            let id = self.resolve_u32_under_guard(id, guard);
            self.program.get_inst(id).map(|n| &n.inst)
        };
        if let Some(&Inst::Select {
            cond,
            if_true,
            if_false,
            ..
        }) = inst_of(val)
            && matches!(inst_of(if_true), Some(Inst::ConstU32(1)))
            && matches!(inst_of(if_false), Some(Inst::ConstU32(0)))
        {
            return matches!(
                inst_of(cond),
                Some(Inst::CmpU32 {
                    op: CmpOp::Lt | CmpOp::Ne,
                    signed: false,
                    ..
                })
            );
        }
        false
    }

    /// Strips a 64-bit carry-in (`+ (carry ? 1 : 0)`) or `+ 0` from the high word of a pointer.
    fn strip_carry_of(&self, hi_val: ValueId, guard: Option<ValueId>) -> ValueId {
        let mut cur = self.resolve_u32_under_guard(hi_val, guard);
        for _ in 0..4 {
            let Some(&Inst::IAdd(a, b)) = self.program.get_inst(cur).map(|n| &n.inst) else {
                break;
            };
            let is_zero = |id| {
                matches!(
                    self.program
                        .get_inst(self.resolve_u32_under_guard(id, guard))
                        .map(|n| &n.inst),
                    Some(Inst::ConstU32(0))
                )
            };
            if is_zero(b) || self.is_carry_term(b, guard) {
                cur = self.resolve_u32_under_guard(a, guard);
            } else if is_zero(a) || self.is_carry_term(a, guard) {
                cur = self.resolve_u32_under_guard(b, guard);
            } else {
                break;
            }
        }
        cur
    }

    /// The load that `value` starts from, and whether nothing was added to what it returned.
    fn loaded_word(
        &self,
        value: ValueId,
        guard: Option<ValueId>,
        depth: u32,
    ) -> Option<(LoadedWord, bool)> {
        let depth = depth.checked_sub(1)?;
        let value = self.resolve_u32_under_guard(value, guard);
        let is_zero = |id| {
            matches!(
                self.program.get_inst(id).map(|n| &n.inst),
                Some(Inst::ConstU32(0))
            )
        };
        match self.program.get_inst(value)?.inst {
            Inst::LoadGlobalU32 {
                cbuf_binding,
                cbuf_byte_offset,
                byte_offset,
                access_bytes: 4,
            } => Some((
                LoadedWord {
                    binding: cbuf_binding,
                    location: cbuf_byte_offset,
                    byte_offset,
                },
                true,
            )),
            // A load of several words returns zero outside of its buffer.
            Inst::Select {
                if_true, if_false, ..
            } if is_zero(if_false) => self.loaded_word(if_true, guard, depth),
            Inst::IAdd(a, b) => {
                if is_zero(a) {
                    return self.loaded_word(b, guard, depth);
                }
                if is_zero(b) {
                    return self.loaded_word(a, guard, depth);
                }
                match (
                    self.loaded_word(a, guard, depth),
                    self.loaded_word(b, guard, depth),
                ) {
                    (Some((word, _)), None) | (None, Some((word, _))) => Some((word, false)),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// Where in a table of pointers `word` is. `None` when the buffer does not live in the driver's
    /// sized descriptor bank (`c[0]`, 16-byte aligned).
    fn table_of(&self, word: LoadedWord) -> Option<PointerTable> {
        if word.binding != DRIVER_BANK
            || word.location > 0xFF8
            || !word.location.is_multiple_of(16)
            || split_table_entry(word.location) != (word.location, None)
            || PointerArray::unpack(word.location).is_some()
            || PointerTable::unpack(word.location).is_some()
        {
            return None;
        }
        let byte_offset = match self.program.get_inst(word.byte_offset).map(|n| &n.inst) {
            Some(&Inst::ISub(lhs, rhs))
                if matches!(
                    self.program.get_inst(rhs).map(|n| &n.inst),
                    Some(&Inst::LoadCbuf {
                        binding,
                        byte_offset,
                    }) if binding == word.binding && byte_offset == word.location
                ) =>
            {
                self.strip_cbuf_base(lhs, word.binding, word.location)
                    .unwrap_or(word.byte_offset)
            }
            _ => word.byte_offset,
        };
        let (first, stride) = scaled_index(&self.program, byte_offset);
        Some(PointerTable {
            holder: word.location,
            first,
            stride,
        })
    }

    /// Buffer and byte offset of an access to `access_bytes` that are `delta` (+ optional runtime
    /// `extra_offset`) past the address in `lo` and `hi`, when the program loaded that address
    /// from a table. `None` for one before it: the memory that is bound starts at the first of the
    /// pointers.
    pub(super) fn table_address(
        &mut self,
        (lo, hi): (ValueId, ValueId),
        (delta, extra_offset, access_bytes): (u32, Option<ValueId>, u32),
        guard: Option<ValueId>,
    ) -> Option<GlobalAddress> {
        let past_access = u32::try_from(delta.cast_signed())
            .ok()?
            .checked_add(access_bytes)?;
        let (word, at_pointer) = self.loaded_word(lo, guard, MAX_ADDRESS_DEPTH)?;
        let hi_stripped = self.strip_carry_of(hi, guard);
        let (high_word, _) = self.loaded_word(hi_stripped, guard, MAX_ADDRESS_DEPTH)?;
        let table = self.table_of(word)?;
        let high = PointerTable {
            first: table.first.checked_add(4)?,
            ..table
        };
        if self.table_of(high_word) != Some(high) {
            return None;
        }
        // A word that could come from anywhere has no such location: its stride is one byte.
        let memory = table.pack(TablePart::Memory)?;
        let place = table.pack(TablePart::Place)?;

        let reach = (at_pointer && extra_offset.is_none()).then_some(past_access);
        self.program
            .table_reach
            .entry((word.binding, memory))
            .and_modify(|old| *old = old.zip(reach).map(|(old, new)| old.max(new)))
            .or_insert(reach);

        let mut start_word = |byte_offset| {
            let byte_offset = self.const_u32(byte_offset);
            self.emit(
                Some(IrType::U32),
                Inst::LoadGlobalU32 {
                    cbuf_binding: word.binding,
                    cbuf_byte_offset: place,
                    byte_offset,
                    access_bytes: 4,
                },
            )
        };
        let (start_lo, start_hi) = (start_word(0), start_word(4));
        // address - start, in 64 bits: what does not fit in the low word is outside.
        let distance = self.emit(Some(IrType::U32), Inst::ISub(lo, start_lo));
        let borrows = self.emit(
            Some(IrType::U1),
            Inst::CmpU32 {
                op: CmpOp::Lt,
                signed: false,
                lhs: lo,
                rhs: start_lo,
            },
        );
        let (one, zero) = (self.const_u32(1), self.const_u32(0));
        let borrow = self.select_u32(borrows, one, zero);
        let high_distance = self.emit(Some(IrType::U32), Inst::ISub(hi, start_hi));
        let near = self.emit(
            Some(IrType::U1),
            Inst::CmpU32 {
                op: CmpOp::Eq,
                signed: false,
                lhs: high_distance,
                rhs: borrow,
            },
        );
        let outside = self.const_u32(OUTSIDE);
        let mut byte_offset = self.select_u32(near, distance, outside);
        if let Some(extra) = extra_offset {
            byte_offset = self.emit(Some(IrType::U32), Inst::IAdd(byte_offset, extra));
        }
        if delta != 0 {
            let d = self.const_u32(delta);
            byte_offset = self.emit(Some(IrType::U32), Inst::IAdd(byte_offset, d));
        }
        Some(GlobalAddress::buffer(word.binding, memory, byte_offset))
    }
}
