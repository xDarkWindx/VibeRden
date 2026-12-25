//! How many elements of an array of pointers the accesses of a program can choose.
//!
//! The array of a run-time index has no known length. That of a choice between pointers has: the
//! program names each of them. Whatever is bound past the last one is a buffer of something else,
//! which would be read, and counted as written, for nothing.

use std::collections::{BTreeMap, BTreeSet};

use super::pass::LocalStoreIndex;
use super::{Inst, IrProgram, PointerArray, ValueId};

/// Most values followed for one access.
const MAX_VALUES: usize = 64;

/// Elements to bind for each pointer array of `program`, by constant buffer and location.
pub(super) fn array_lens(program: &IrProgram) -> BTreeMap<(u32, u32), u32> {
    let locals = LocalStoreIndex::build(program);
    let mut lens = BTreeMap::new();
    let insts = program.blocks.iter().flat_map(|block| &block.insts);
    for (key, byte_offset) in insts.filter_map(|node| buffer_access(&node.inst)) {
        if let Some(array) = PointerArray::unpack(key.1) {
            let len = last_element(program, &locals, array, byte_offset)
                .map_or(PointerArray::MAX_LEN, |last| last.saturating_add(1));
            let known = lens.entry(key).or_insert(len);
            *known = len.max(*known);
        }
    }
    lens
}

/// Constant buffer and location of the buffer that `inst` uses, and where in it.
const fn buffer_access(inst: &Inst) -> Option<((u32, u32), ValueId)> {
    match *inst {
        Inst::LoadGlobalU32 {
            cbuf_binding,
            cbuf_byte_offset,
            byte_offset,
            ..
        }
        | Inst::SsboInBounds {
            cbuf_binding,
            cbuf_byte_offset,
            byte_offset,
            ..
        }
        | Inst::StoreGlobalU32 {
            cbuf_binding,
            cbuf_byte_offset,
            byte_offset,
            ..
        }
        | Inst::AtomicGlobalU32 {
            cbuf_binding,
            cbuf_byte_offset,
            byte_offset,
            ..
        }
        | Inst::AtomicGlobalCasU32 {
            cbuf_binding,
            cbuf_byte_offset,
            byte_offset,
            ..
        } => Some(((cbuf_binding, cbuf_byte_offset), byte_offset)),
        _ => None,
    }
}

/// The last element of `array` that an access at `byte_offset` can choose. `None` when that is only
/// known at run time.
fn last_element(
    program: &IrProgram,
    locals: &LocalStoreIndex,
    array: PointerArray,
    byte_offset: ValueId,
) -> Option<u32> {
    let Inst::ElementOffset { element, .. } = program.get_inst(byte_offset)?.inst else {
        return None;
    };
    let mut last = 0;
    let mut seen = BTreeSet::new();
    let mut open = vec![element];
    while let Some(value) = open.pop() {
        if !seen.insert(value) {
            continue;
        }
        if seen.len() > MAX_VALUES {
            return None;
        }
        match program.get_inst(value)?.inst {
            Inst::ConstU32(offset) => {
                let bytes = offset.checked_sub(array.first);
                let index = bytes.and_then(|bytes| bytes.checked_div(array.stride));
                // One that is not in the array reads zero, however long the array is.
                let index = index.filter(|&index| index < PointerArray::MAX_LEN);
                last = last.max(index.unwrap_or(0));
            }
            Inst::Select {
                if_true, if_false, ..
            } => open.extend([if_true, if_false]),
            Inst::LoadLocal(_) => open.extend(locals.stores_of(value)?),
            _ => return None,
        }
    }
    Some(last)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contract::ShaderStage;
    use crate::ir::{BlockId, IrType, LocalId};

    const ARRAY: PointerArray = PointerArray {
        first: 0x50,
        stride: 0x10,
        entry: None,
    };

    /// Lengths found when each of `elements` of [`ARRAY`] is read by one access.
    fn len_of(make: impl Fn(&mut IrProgram, BlockId) -> Vec<ValueId>) -> u32 {
        let mut program = IrProgram::new(ShaderStage::Compute);
        let block = program.new_block();
        for element in make(&mut program, block) {
            let byte_offset = emit(&mut program, block, Inst::ConstU32(4));
            let offset = Inst::ElementOffset {
                element,
                byte_offset,
            };
            let byte_offset = emit(&mut program, block, offset);
            let read = Inst::LoadGlobalU32 {
                cbuf_binding: 3,
                cbuf_byte_offset: ARRAY.pack().unwrap(),
                byte_offset,
                access_bytes: 4,
            };
            emit(&mut program, block, read);
        }
        let lens = array_lens(&program);
        assert_eq!(lens.len(), 1);
        lens[&(3, ARRAY.pack().unwrap())]
    }

    fn emit(program: &mut IrProgram, block: BlockId, inst: Inst) -> ValueId {
        program.emit(block, Some(IrType::U32), inst)
    }

    fn choice(program: &mut IrProgram, block: BlockId, offsets: [u32; 2]) -> ValueId {
        let cond = program.emit(block, Some(IrType::U1), Inst::ConstBool(true));
        let [if_true, if_false] = offsets.map(|at| emit(program, block, Inst::ConstU32(at)));
        let select = Inst::Select {
            cond,
            if_true,
            if_false,
            ty: IrType::U32,
        };
        emit(program, block, select)
    }

    fn store(program: &mut IrProgram, block: BlockId, local: LocalId, value: ValueId) {
        program.emit(block, None, Inst::StoreLocal { local, value });
    }

    #[test]
    fn a_choice_between_pointers_reaches_no_other_element() {
        assert_eq!(len_of(|p, b| vec![choice(p, b, [0x50, 0x60])]), 2);
        assert_eq!(len_of(|p, b| vec![choice(p, b, [0x90, 0x50])]), 5);
        // The longest of the accesses counts.
        let both = |p: &mut IrProgram, b| {
            [[0x70, 0x50], [0x50, 0x60]]
                .map(|c| choice(p, b, c))
                .to_vec()
        };
        assert_eq!(len_of(both), 3);
        // What is before the array, or past the longest one, is in none.
        assert_eq!(len_of(|p, b| vec![choice(p, b, [0x40, 0x50])]), 1);
        assert_eq!(len_of(|p, b| vec![choice(p, b, [0x60, 0x150])]), 2);
    }

    #[test]
    fn an_index_of_the_run_time_reaches_as_many_as_there_can_be() {
        let index = |p: &mut IrProgram, b| {
            let load = Inst::LoadCbuf {
                binding: 0,
                byte_offset: 0,
            };
            emit(p, b, load)
        };
        assert_eq!(len_of(|p, b| vec![index(p, b)]), PointerArray::MAX_LEN);
        // Also when another access chooses between two.
        let with_choice = |p: &mut IrProgram, b| vec![choice(p, b, [0x50, 0x60]), index(p, b)];
        assert_eq!(len_of(with_choice), PointerArray::MAX_LEN);
        let choice_of_index = |p: &mut IrProgram, b| {
            let cond = p.emit(b, Some(IrType::U1), Inst::ConstBool(true));
            let (if_true, if_false) = (index(p, b), emit(p, b, Inst::ConstU32(0x50)));
            let select = Inst::Select {
                cond,
                if_true,
                if_false,
                ty: IrType::U32,
            };
            vec![emit(p, b, select)]
        };
        assert_eq!(len_of(choice_of_index), PointerArray::MAX_LEN);
    }

    #[test]
    fn a_choice_is_followed_through_registers() {
        // The register keeps its element in turns of a loop that never sets it again.
        let kept = |p: &mut IrProgram, first: BlockId| {
            let local = p.new_local(IrType::U32);
            let chosen = choice(p, first, [0x50, 0x80]);
            store(p, first, local, chosen);
            let old = emit(p, first, Inst::LoadLocal(local));
            store(p, first, local, old);
            vec![emit(p, first, Inst::LoadLocal(local))]
        };
        assert_eq!(len_of(kept), 4);
        // Nobody says what this one holds.
        let unset = |p: &mut IrProgram, b| {
            let local = p.new_local(IrType::U32);
            vec![emit(p, b, Inst::LoadLocal(local))]
        };
        assert_eq!(len_of(unset), PointerArray::MAX_LEN);
    }
}
