//! Offsets that a program computes from an index known only at run time.

use crate::ir::{Inst, IrProgram, ValueId};

/// Deepest index expression followed.
const MAX_INDEX_DEPTH: u32 = 4;

/// Splits `value` into `constant + n * stride`, with `n` known only at run time.
///
/// A stride of zero is a plain constant. Unknown values have stride 1.
pub(super) fn scaled_index(program: &IrProgram, value: ValueId) -> (u32, u32) {
    split(program, value, MAX_INDEX_DEPTH)
}

fn split(program: &IrProgram, value: ValueId, depth: u32) -> (u32, u32) {
    const UNKNOWN: (u32, u32) = (0, 1);
    let Some(node) = program.get_inst(value) else {
        return UNKNOWN;
    };
    let Some(depth) = depth.checked_sub(1) else {
        return UNKNOWN;
    };
    let scaled = |v: ValueId, factor: ValueId| match split(program, factor, depth) {
        (factor, 0) => {
            let (constant, stride) = split(program, v, depth);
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
            let (ca, sa) = split(program, a, depth);
            let (cb, sb) = split(program, b, depth);
            (ca.wrapping_add(cb), gcd(sa, sb))
        }
        Inst::Shl(v, amount) => match split(program, amount, depth) {
            (amount @ 0..=31, 0) => {
                let (constant, stride) = split(program, v, depth);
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
