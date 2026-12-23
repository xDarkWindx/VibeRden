//! Global memory through an array of pointers in a constant buffer (`c[bank][first + i * stride]`
//! with `i` known only at run time).
//!
//! A storage buffer needs its address before the draw, so every element the index can reach
//! ([`PointerArray::locations`]) is bound, as one array of descriptors. The shader keeps, next to
//! each register that holds such a pointer, which element it came from ([`ElementPointer`]), and an
//! access indexes the descriptors by that.

use crate::contract::ShaderError;
use crate::frontend::ampere::decode::{REG_RZ, UREG_URZ};
use crate::frontend::ampere::lower::{AmpereLowerCtx, CbufOrigin};
use crate::ir::{Inst, IrProgram, IrType, LocalId, PointerArray, ValueId};

/// Deepest index expression followed ([`scaled_index`]).
const MAX_INDEX_DEPTH: u32 = 4;

/// Deepest address expression followed to the pointer it starts from.
const MAX_ADDRESS_DEPTH: u32 = 4;

/// Run-time identity of a pointer that came from an array.
#[derive(Debug, Clone, Copy)]
pub(super) struct ElementPointer {
    /// Constant buffer offset of the element.
    pub(super) element: ValueId,
    /// Low word of the pointer before the shader added anything to it.
    pub(super) base_lo: ValueId,
}

/// Where a global memory instruction goes.
#[derive(Debug, Clone, Copy)]
pub(super) struct GlobalAddress {
    pub(super) bank: u32,
    pub(super) location: u32,
    byte_offset: ValueId,
    pub(super) element: Option<ElementAddress>,
}

/// The rest of a [`GlobalAddress`] whose location is a pointer array.
#[derive(Debug, Clone, Copy)]
pub(super) struct ElementAddress {
    array: PointerArray,
    element: ValueId,
    /// Low word of the address, for the accesses smaller than a word.
    pub(super) address_lo: ValueId,
    /// Offset from the pointer as the array holds it, when it is a constant.
    fixed_offset: Option<u32>,
}

impl GlobalAddress {
    /// An address in the one buffer that `location` names.
    pub(super) const fn buffer(bank: u32, location: u32, byte_offset: ValueId) -> Self {
        Self {
            bank,
            location,
            byte_offset,
            element: None,
        }
    }
}

/// Splits `value` into `constant + n * stride`, with `n` known only at run time.
///
/// A stride of zero is a plain constant. Unknown values have stride 1.
fn scaled_index(program: &IrProgram, value: ValueId, depth: u32) -> (u32, u32) {
    const UNKNOWN: (u32, u32) = (0, 1);
    let Some(node) = program.get_inst(value) else {
        return UNKNOWN;
    };
    let Some(depth) = depth.checked_sub(1) else {
        return UNKNOWN;
    };
    let scaled = |v: ValueId, factor: ValueId| match scaled_index(program, factor, depth) {
        (factor, 0) => {
            let (constant, stride) = scaled_index(program, v, depth);
            (
                constant.wrapping_mul(factor),
                stride.checked_mul(factor).unwrap_or(1),
            )
        }
        _ => UNKNOWN,
    };
    match node.inst {
        Inst::ConstU32(c) => (c, 0),
        Inst::IAdd(a, b) => {
            let (ca, sa) = scaled_index(program, a, depth);
            let (cb, sb) = scaled_index(program, b, depth);
            (ca.wrapping_add(cb), gcd(sa, sb))
        }
        Inst::Shl(v, amount) => match scaled_index(program, amount, depth) {
            (amount @ 0..=31, 0) => {
                let (constant, stride) = scaled_index(program, v, depth);
                (
                    constant << amount,
                    stride.checked_mul(1 << amount).unwrap_or(1),
                )
            }
            _ => UNKNOWN,
        },
        Inst::IMul(a, b) => match scaled(a, b) {
            UNKNOWN => scaled(b, a),
            known => known,
        },
        _ => UNKNOWN,
    }
}

const fn gcd(mut a: u32, mut b: u32) -> u32 {
    while let Some(rest) = a.checked_rem(b) {
        (a, b) = (b, rest);
    }
    a
}

/// The array of pointers that `value` can be an offset into: a multiple of at least 8 bytes plus a
/// constant.
pub(super) fn array_index(program: &IrProgram, value: ValueId) -> Option<PointerArray> {
    match scaled_index(program, value, MAX_INDEX_DEPTH) {
        (_, 0..=7) => None,
        (first, stride) => Some(PointerArray {
            first,
            stride,
            entry: None,
        }),
    }
}

impl AmpereLowerCtx<'_> {
    fn add_u32(&mut self, a: ValueId, b: ValueId) -> ValueId {
        self.emit(Some(IrType::U32), Inst::IAdd(a, b))
    }

    /// Remembers that `words` are the pointer in the array element at `element`.
    pub(super) fn track_element(&mut self, words: &[ValueId], element: ValueId) {
        if let Some(&base_lo) = words.first() {
            let pointer = ElementPointer { element, base_lo };
            self.element_pointers
                .extend(words.iter().map(|&word| (word, pointer)));
        }
    }

    /// The array pointer that the address word `value` was computed from.
    fn element_pointer(&self, value: ValueId) -> Option<ElementPointer> {
        fn find(ctx: &AmpereLowerCtx<'_>, value: ValueId, depth: u32) -> Option<ElementPointer> {
            if let Some(&pointer) = ctx.element_pointers.get(&value) {
                return Some(pointer);
            }
            let depth = depth.checked_sub(1)?;
            match ctx.program.get_inst(value)?.inst {
                Inst::IAdd(a, b)
                | Inst::Select {
                    if_true: a,
                    if_false: b,
                    ..
                } => find(ctx, a, depth).or_else(|| find(ctx, b, depth)),
                Inst::ISub(a, _) => find(ctx, a, depth),
                _ => None,
            }
        }
        find(self, value, MAX_ADDRESS_DEPTH)
    }

    /// Carries the element of `val`, just computed for a register, to the value the register ends
    /// up with. `kept` is the condition and the previous value when the write is predicated.
    pub(super) fn follow_element(
        &mut self,
        key: (bool, u8),
        origin: Option<CbufOrigin>,
        val: ValueId,
        kept: Option<(ValueId, ValueId)>,
        written: ValueId,
    ) {
        if !origin.is_some_and(CbufOrigin::is_pointer_array) {
            return;
        }
        let Some(mut pointer) = self.element_pointer(val) else {
            return;
        };
        if let Some((cond, old)) = kept
            && let Some(old) = self.element_pointers.get(&old).copied()
        {
            pointer = ElementPointer {
                element: self.select_u32(cond, pointer.element, old.element),
                base_lo: self.select_u32(cond, pointer.base_lo, old.base_lo),
            };
        }
        self.set_element(key, written, pointer);
    }

    /// Remembers that the register `key`, which now holds `written`, points into an element.
    pub(super) fn set_element(
        &mut self,
        key: (bool, u8),
        written: ValueId,
        pointer: ElementPointer,
    ) {
        self.element_pointers.insert(written, pointer);
        if self.use_locals {
            let locals = self.element_locals(key);
            for (local, value) in locals.into_iter().zip([pointer.element, pointer.base_lo]) {
                self.emit(None, Inst::StoreLocal { local, value });
            }
        }
    }

    /// Locals that carry the element of a register from one block to the next.
    pub(super) fn element_locals(&mut self, key: (bool, u8)) -> [LocalId; 2] {
        if let Some(&locals) = self.element_locals.get(&key) {
            return locals;
        }
        let locals = [
            self.program.new_local(IrType::U32),
            self.program.new_local(IrType::U32),
        ];
        self.element_locals.insert(key, locals);
        locals
    }

    /// Restores the element of a register that `value` was just loaded from.
    pub(super) fn load_element(&mut self, key: (bool, u8), value: ValueId) {
        if let Some(&[element, base_lo]) = self.element_locals.get(&key) {
            let pointer = ElementPointer {
                element: self.emit(Some(IrType::U32), Inst::LoadLocal(element)),
                base_lo: self.emit(Some(IrType::U32), Inst::LoadLocal(base_lo)),
            };
            self.element_pointers.insert(value, pointer);
        }
    }

    /// Target of an access whose pointer, in the pair of `reg` or of `uniform_reg`, came from the
    /// array `origin`; the other register is an offset.
    pub(super) fn pointer_array_address(
        &mut self,
        origin: CbufOrigin,
        reg: u8,
        uniform_reg: Option<u8>,
        base_is_uniform: bool,
        delta: u32,
        insn_offset: u32,
    ) -> Result<GlobalAddress, ShaderError> {
        let (bank, location) = origin.base();
        self.known_ssbos.insert((bank, location));
        let uniform_reg = uniform_reg.unwrap_or(UREG_URZ);
        let (lo, hi, index) = if base_is_uniform {
            let index = (reg != REG_RZ).then(|| self.read_u32(reg));
            let hi = self.read_ur(uniform_reg.saturating_add(1));
            (self.read_ur(uniform_reg), hi, index)
        } else {
            let index = (uniform_reg != UREG_URZ).then(|| self.read_ur(uniform_reg));
            let hi = self.read_u32(reg.saturating_add(1));
            (self.read_u32(reg), hi, index)
        };
        let pointer = self
            .element_pointer(lo)
            .or_else(|| self.element_pointer(hi));
        let (Some(array), Some(pointer)) = (PointerArray::unpack(location), pointer) else {
            // The element may only be known once the other blocks have been seen.
            self.origin_missing = true;
            if self.probing_origins {
                return Ok(GlobalAddress::buffer(0, 0, lo));
            }
            return Err(ShaderError::UnsupportedFeature {
                offset: insn_offset,
                detail: "Ampere pointer from an array lost its element",
            });
        };
        let mut offset = self.const_u32(delta);
        if let Some(index) = index {
            offset = self.add_u32(offset, index);
        }
        let address_lo = self.add_u32(lo, offset);
        // Every element has its own low bits, so offsets count from where the buffers are bound: the
        // pointer rounded down to the alignment of the host.
        let align = self.config.device_caps.effective_ssbo_offset_align();
        let keep = self.const_u32(!align.saturating_sub(1));
        let start = self.emit(Some(IrType::U32), Inst::BitAnd(pointer.base_lo, keep));
        let byte_offset = self.emit(Some(IrType::U32), Inst::ISub(address_lo, start));
        let at_element = matches!(origin, CbufOrigin::Exact { .. });
        Ok(GlobalAddress {
            bank,
            location,
            byte_offset,
            element: Some(ElementAddress {
                array,
                element: pointer.element,
                address_lo,
                fixed_offset: (at_element && index.is_none()).then_some(delta),
            }),
        })
    }

    /// Offset operand of an access `delta` bytes past `target`.
    pub(super) fn buffer_offset(&mut self, target: GlobalAddress, delta: u32) -> ValueId {
        let byte_offset = if delta == 0 {
            target.byte_offset
        } else {
            let delta = self.const_u32(delta);
            self.add_u32(target.byte_offset, delta)
        };
        match target.element {
            None => byte_offset,
            Some(ElementAddress { element, .. }) => self.emit(
                Some(IrType::U32),
                Inst::ElementOffset {
                    element,
                    byte_offset,
                },
            ),
        }
    }

    /// Origin of the last of `words`, which a load from `target` returned, when a pointer can be
    /// there: at a fixed entry of a table that a constant buffer points to.
    pub(super) fn loaded_pointer_origin(
        &mut self,
        target: GlobalAddress,
        words: &[ValueId],
    ) -> Option<CbufOrigin> {
        let word = u32::try_from(words.len()).ok()?.checked_sub(1)?;
        let Some(address) = target.element else {
            return self.table_entry_origin(target.bank, target.location, target.byte_offset, word);
        };
        if address.array.entry.is_some() || word > 1 {
            return None;
        }
        let entry = address.fixed_offset?.checked_add(word.checked_mul(4)?)?;
        let array = PointerArray {
            entry: Some(entry),
            ..address.array
        };
        let origin = CbufOrigin::Exact {
            bank: target.bank,
            byte_offset: array.pack()?,
        };
        self.track_element(words, address.element);
        Some(origin)
    }

    pub(super) fn select_u32(
        &mut self,
        cond: ValueId,
        if_true: ValueId,
        if_false: ValueId,
    ) -> ValueId {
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
