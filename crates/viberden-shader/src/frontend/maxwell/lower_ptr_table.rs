//! Global memory through a pointer that the program itself loaded from a table in memory
//! ([`PointerTable`]).

use crate::frontend::maxwell::lower::LowerCtx;
use crate::frontend::maxwell::reg_origin::CbufWord;
use crate::frontend::scaled_index::scaled_index;
use crate::ir::{CmpOp, Inst, IrType, PointerTable, TablePart, ValueId, split_table_entry};

/// Deepest address expression followed to the load it starts from.
const MAX_ADDRESS_DEPTH: u32 = 6;

/// An offset past the end of every buffer that can be bound, wherever an access adds to it.
const OUTSIDE: u32 = 0x8000_0000;

/// A word that the program loaded from a storage buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct LoadedWord {
    binding: u32,
    location: u32,
    byte_offset: ValueId,
}

impl LowerCtx<'_> {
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

    /// Where in a table of pointers `word` is. `None` when the driver did not declare the size of the
    /// buffer.
    fn table_of(&self, word: LoadedWord) -> Option<PointerTable> {
        let descriptor = CbufWord {
            binding: word.binding,
            byte_offset: word.location,
        };
        if split_table_entry(word.location) != (word.location, None)
            || !descriptor.is_nvn_descriptor()
        {
            return None;
        }
        let (first, stride) = scaled_index(&self.program, word.byte_offset);
        Some(PointerTable {
            holder: word.location,
            first,
            stride,
        })
    }

    /// Buffer and byte offset of an access to `access_bytes` that are `delta` past the address in
    /// `lo` and `hi`, when the program loaded that address from a table. `None` for one before it:
    /// the memory that is bound starts at the first of the pointers.
    pub(super) fn table_address(
        &mut self,
        (lo, hi): (ValueId, ValueId),
        (delta, access_bytes): (u32, u32),
        guard: Option<ValueId>,
    ) -> Option<(u32, u32, ValueId)> {
        let past_access = u32::try_from(delta.cast_signed())
            .ok()?
            .checked_add(access_bytes)?;
        let (word, at_pointer) = self.loaded_word(lo, guard, MAX_ADDRESS_DEPTH)?;
        let (high_word, _) =
            self.loaded_word(self.strip_carry_of(hi, lo, guard), guard, MAX_ADDRESS_DEPTH)?;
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

        let reach = at_pointer.then_some(past_access);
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
        let from_start = self.select_u32(near, distance, outside);
        let byte_offset = self.add_byte_delta(from_start, delta);
        Some((word.binding, memory, byte_offset))
    }

    fn select_u32(&mut self, cond: ValueId, if_true: ValueId, if_false: ValueId) -> ValueId {
        self.emit(
            Some(IrType::U32),
            Inst::Select {
                cond,
                if_true,
                if_false,
                ty: IrType::U32,
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use crate::contract::{ShaderError, TranslateConfig};
    use crate::header::MaxwellHeader;
    use crate::ir::{PointerTable, TablePart};
    use crate::{SsboBinding, translate_maxwell_to_spirv};

    const LOAD_INDEX: u64 = 0xEFD8_7F80_2FC7_FF00; // ald r0, a[0x2fc]
    const ENTRY_LO: u64 = 0x4C18_8180_0447_0000; // iscadd.cc r0, r0, c0[0x110], 3
    const ENTRY_HI: u64 = 0x4C10_0800_0457_FF01; // iadd.x r1, rz, c0[0x114]
    const LOAD_POINTER: u64 = 0xEED5_2000_0007_0000; // ldg.e.b64 r0, [r0]
    const STORE: u64 = 0xEEDC_2000_0007_0002; // stg.e.u32 r2, [r0]
    const EXIT: u64 = 0xE300_0000_0007_000F;

    /// Adds `bytes` to the immediate offset of a global memory instruction.
    const fn past(instruction: u64, bytes: u64) -> u64 {
        instruction.strict_add(bytes << 20)
    }

    fn buffers(instructions: &[u64]) -> Result<Vec<SsboBinding>, ShaderError> {
        let mut code = Vec::new();
        for three in instructions.chunks(3) {
            code.extend(0u64.to_le_bytes());
            for at in 0..3 {
                let nop = 0x50B0_0000_0007_0F00;
                code.extend(three.get(at).copied().unwrap_or(nop).to_le_bytes());
            }
        }
        let header = MaxwellHeader::synthetic_vertex(&[], 0xF, &[]);
        let stream = [&header[..], &code].concat();
        let resources = translate_maxwell_to_spirv(&stream, &TranslateConfig::default())?.resources;
        // The host needs the size of the table, which is behind its address.
        let bank = resources.cbufs.iter().find(|cbuf| cbuf.binding == 0);
        assert!(bank.is_some_and(|bank| bank.max_byte_offset >= 0x11C));
        Ok(resources.ssbos)
    }

    /// Location, whether it is written, and the bytes known to be reached.
    fn named(buffers: &[SsboBinding]) -> Vec<(u32, bool, u32)> {
        let name = |b: &SsboBinding| (b.cbuf_byte_offset, b.writable, b.min_byte_range);
        buffers.iter().map(name).collect()
    }

    #[test]
    fn a_pointer_from_a_table_names_the_table_its_memory_and_its_place() {
        let table = PointerTable {
            holder: 0x110,
            first: 0,
            stride: 8,
        };
        let expected = |table: PointerTable, writable, reach| {
            let (memory, place) = (TablePart::Memory, TablePart::Place);
            [
                (table.pack(memory).unwrap(), writable, reach),
                (table.pack(place).unwrap(), false, PointerTable::PLACE_BYTES),
            ]
        };
        let load = [LOAD_INDEX, ENTRY_LO, ENTRY_HI, LOAD_POINTER];
        let with = |rest: &[u64]| buffers(&[&load, rest, &[EXIT]].concat()).unwrap();

        let stores = with(&[past(STORE, 0x10), STORE]);
        assert_eq!(named(&stores)[1..], expected(table, true, 0x14));
        let loads = with(&[past(LOAD_POINTER, 0x18)]);
        assert_eq!(named(&loads)[1..], expected(table, false, 0x20));
        assert_eq!(named(&stores)[0].0, 0x110);

        // An index moves the address any distance past the pointer.
        let add_index = 0x5C10_0000_0037_0000; // iadd r0, r0, r3
        assert_eq!(
            named(&with(&[add_index, STORE]))[1..],
            expected(table, true, 0)
        );
        assert_eq!(
            named(&with(&[STORE, add_index, STORE]))[1..],
            expected(table, true, 0)
        );

        let load_4 = past(LOAD_POINTER, 4);
        let shifted = [LOAD_INDEX, ENTRY_LO, ENTRY_HI, load_4, STORE, EXIT];
        let table = PointerTable { first: 4, ..table };
        let shifted = buffers(&shifted).unwrap();
        assert_eq!(named(&shifted)[1..], expected(table, true, 4));
    }

    #[test]
    fn a_pointer_that_nobody_can_find_beforehand_is_refused() {
        let refused = |code: &[u64]| match buffers(code) {
            Err(ShaderError::UnsupportedFeature { detail, .. }) => {
                detail.contains("not resolvable")
            }
            _ => false,
        };
        let with = |load: [u64; 4]| [&load[..], &[STORE, EXIT]].concat();
        // Nothing before the first of the pointers is bound.
        let load = [LOAD_INDEX, ENTRY_LO, ENTRY_HI, LOAD_POINTER];
        let before = STORE | 0xFF_FFFCu64 << 20;
        assert!(refused(&[&load[..], &[before, EXIT]].concat()));
        // Any byte can be the first of an entry.
        let unscaled = ENTRY_LO & !(0x1F << 39);
        assert!(refused(&with([
            LOAD_INDEX,
            unscaled,
            ENTRY_HI,
            LOAD_POINTER
        ])));
        // The driver keeps no descriptors at 0x80, so nobody knows how long that table is.
        let elsewhere = |word: u64| word & !(0x3FFF << 20) | (0x20 + (word >> 20 & 1)) << 20;
        let unsized_table = [
            LOAD_INDEX,
            elsewhere(ENTRY_LO),
            elsewhere(ENTRY_HI),
            LOAD_POINTER,
        ];
        assert!(refused(&with(unsized_table)));
        // The two halves come from different entries.
        let low = 0xEED4_2000_0007_0004; // ldg.e.u32 r4, [r0]
        let high = past(0xEED4_2000_0007_0005, 12); // ldg.e.u32 r5, [r0 + 12]
        let store = 0xEEDC_2000_0007_0402; // stg.e.u32 r2, [r4]
        let halves = |high| [LOAD_INDEX, ENTRY_LO, ENTRY_HI, low, high, store, EXIT];
        assert!(refused(&halves(high)));
        assert!(buffers(&halves(past(0xEED4_2000_0007_0005, 4))).is_ok());
    }
}
