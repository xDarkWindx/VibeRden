//! SPIR-V 1.3 ALU, GLSL.std.450, and half-float pack/unpack instruction emission.

use std::collections::BTreeMap;

use crate::backend::spirv::emit::SpirvBuilder;
use crate::backend::spirv::ops::{
    GLSL_CEIL, GLSL_COS, GLSL_EXP2, GLSL_FABS, GLSL_FIND_SMSB, GLSL_FIND_UMSB, GLSL_FLOOR,
    GLSL_FMA, GLSL_FMAX, GLSL_FMIN, GLSL_INVERSE_SQRT, GLSL_LOG2, GLSL_PACK_HALF_2X16,
    GLSL_ROUND_EVEN, GLSL_SABS, GLSL_SIN, GLSL_SMAX, GLSL_SMIN, GLSL_SQRT, GLSL_TRUNC, GLSL_UMAX,
    GLSL_UMIN, GLSL_UNPACK_HALF_2X16, OP_BIT_COUNT, OP_BIT_REVERSE, OP_BITCAST, OP_BITFIELD_INSERT,
    OP_BITFIELD_S_EXTRACT, OP_BITFIELD_U_EXTRACT, OP_BITWISE_AND, OP_BITWISE_OR, OP_BITWISE_XOR,
    OP_COMPOSITE_CONSTRUCT, OP_COMPOSITE_EXTRACT, OP_CONVERT_F_TO_S, OP_CONVERT_F_TO_U,
    OP_CONVERT_S_TO_F, OP_CONVERT_U_TO_F, OP_EXT_INST, OP_FADD, OP_FDIV, OP_FMUL, OP_FNEGATE,
    OP_IADD, OP_IEQUAL, OP_IMUL, OP_INOT_EQUAL, OP_ISUB, OP_LOGICAL_AND, OP_LOGICAL_NOT,
    OP_LOGICAL_NOT_EQUAL, OP_LOGICAL_OR, OP_NOT, OP_SELECT, OP_SGREATER_THAN,
    OP_SGREATER_THAN_EQUAL, OP_SHIFT_LEFT_LOGICAL, OP_SHIFT_RIGHT_ARITHMETIC,
    OP_SHIFT_RIGHT_LOGICAL, OP_SLESS_THAN, OP_SLESS_THAN_EQUAL, OP_SMUL_EXTENDED, OP_UGREATER_THAN,
    OP_UGREATER_THAN_EQUAL, OP_ULESS_THAN, OP_ULESS_THAN_EQUAL, OP_UMUL_EXTENDED, cmp_f32_opcode,
    push_op,
};
use crate::contract::ShaderError;
use crate::ir::{CmpOp, Inst, ValueId};

pub(super) fn lookup_val(v: ValueId, map: &BTreeMap<ValueId, u32>) -> Result<u32, ShaderError> {
    map.get(&v).copied().ok_or(ShaderError::InvalidSpirv {
        word_offset: 0,
        reason: "SSA value used before definition",
    })
}

fn emit_binary(
    b: &mut SpirvBuilder<'_>,
    op: u16,
    ty: u32,
    lhs: ValueId,
    rhs: ValueId,
    val_map: &BTreeMap<ValueId, u32>,
) -> Result<u32, ShaderError> {
    let la = lookup_val(lhs, val_map)?;
    let lb = lookup_val(rhs, val_map)?;
    let res = b.alloc_id();
    push_op(&mut b.body, op, &[ty, res, la, lb]);
    Ok(res)
}

fn emit_unary(
    b: &mut SpirvBuilder<'_>,
    op: u16,
    ty: u32,
    src: ValueId,
    val_map: &BTreeMap<ValueId, u32>,
) -> Result<u32, ShaderError> {
    let ls = lookup_val(src, val_map)?;
    let res = b.alloc_id();
    push_op(&mut b.body, op, &[ty, res, ls]);
    Ok(res)
}

fn emit_glsl_unary(
    b: &mut SpirvBuilder,
    ext_op: u32,
    ty: u32,
    src: ValueId,
    val_map: &BTreeMap<ValueId, u32>,
) -> Result<u32, ShaderError> {
    let ls = lookup_val(src, val_map)?;
    let res = b.alloc_id();
    push_op(
        &mut b.body,
        OP_EXT_INST,
        &[ty, res, b.glsl_ext_id, ext_op, ls],
    );
    Ok(res)
}

fn emit_glsl_binary(
    b: &mut SpirvBuilder,
    ext_op: u32,
    ty: u32,
    lhs: ValueId,
    rhs: ValueId,
    val_map: &BTreeMap<ValueId, u32>,
) -> Result<u32, ShaderError> {
    let la = lookup_val(lhs, val_map)?;
    let lb = lookup_val(rhs, val_map)?;
    let res = b.alloc_id();
    push_op(
        &mut b.body,
        OP_EXT_INST,
        &[ty, res, b.glsl_ext_id, ext_op, la, lb],
    );
    Ok(res)
}

fn emit_mul_hi(
    b: &mut SpirvBuilder<'_>,
    spv_op: u16,
    a: ValueId,
    c: ValueId,
    val_map: &BTreeMap<ValueId, u32>,
) -> Result<u32, ShaderError> {
    let (la, lc) = (lookup_val(a, val_map)?, lookup_val(c, val_map)?);
    let pair_ty = b.ty_struct_u32_pair();
    let pair_id = b.alloc_id();
    push_op(&mut b.body, spv_op, &[pair_ty, pair_id, la, lc]);
    let hi_id = b.alloc_id();
    push_op(
        &mut b.body,
        OP_COMPOSITE_EXTRACT,
        &[b.ty_u32, hi_id, pair_id, 1],
    );
    Ok(hi_id)
}

pub(super) fn emit_alu_inst(
    b: &mut SpirvBuilder<'_>,
    inst: &Inst,
    val_map: &BTreeMap<ValueId, u32>,
) -> Result<Option<u32>, ShaderError> {
    let res = match *inst {
        Inst::FAdd(a, c) => emit_binary(b, OP_FADD, b.ty_f32, a, c, val_map)?,
        Inst::FMul(a, c) => emit_binary(b, OP_FMUL, b.ty_f32, a, c, val_map)?,
        Inst::FDiv(a, c) => emit_binary(b, OP_FDIV, b.ty_f32, a, c, val_map)?,
        Inst::FFma(a, m, c) => {
            let (la, lm, lc) = (
                lookup_val(a, val_map)?,
                lookup_val(m, val_map)?,
                lookup_val(c, val_map)?,
            );
            let id = b.alloc_id();
            push_op(
                &mut b.body,
                OP_EXT_INST,
                &[b.ty_f32, id, b.glsl_ext_id, GLSL_FMA, la, lm, lc],
            );
            id
        }
        Inst::FNeg(a) => emit_unary(b, OP_FNEGATE, b.ty_f32, a, val_map)?,
        Inst::FAbs(a) => emit_glsl_unary(b, GLSL_FABS, b.ty_f32, a, val_map)?,
        Inst::FSqrt(a) => emit_glsl_unary(b, GLSL_SQRT, b.ty_f32, a, val_map)?,
        Inst::FInvSqrt(a) => emit_glsl_unary(b, GLSL_INVERSE_SQRT, b.ty_f32, a, val_map)?,
        Inst::FSin(a) => emit_glsl_unary(b, GLSL_SIN, b.ty_f32, a, val_map)?,
        Inst::FCos(a) => emit_glsl_unary(b, GLSL_COS, b.ty_f32, a, val_map)?,
        Inst::FExp2(a) => emit_glsl_unary(b, GLSL_EXP2, b.ty_f32, a, val_map)?,
        Inst::FLog2(a) => emit_glsl_unary(b, GLSL_LOG2, b.ty_f32, a, val_map)?,
        Inst::FMin(a, c) => emit_glsl_binary(b, GLSL_FMIN, b.ty_f32, a, c, val_map)?,
        Inst::FMax(a, c) => emit_glsl_binary(b, GLSL_FMAX, b.ty_f32, a, c, val_map)?,
        Inst::FRoundEven(a) => emit_glsl_unary(b, GLSL_ROUND_EVEN, b.ty_f32, a, val_map)?,
        Inst::FFloor(a) => emit_glsl_unary(b, GLSL_FLOOR, b.ty_f32, a, val_map)?,
        Inst::FCeil(a) => emit_glsl_unary(b, GLSL_CEIL, b.ty_f32, a, val_map)?,
        Inst::FTrunc(a) => emit_glsl_unary(b, GLSL_TRUNC, b.ty_f32, a, val_map)?,
        Inst::IAdd(a, c) => emit_binary(b, OP_IADD, b.ty_u32, a, c, val_map)?,
        Inst::ISub(a, c) => emit_binary(b, OP_ISUB, b.ty_u32, a, c, val_map)?,
        Inst::IMul(a, c) => emit_binary(b, OP_IMUL, b.ty_u32, a, c, val_map)?,
        Inst::UMulHi(a, c) => emit_mul_hi(b, OP_UMUL_EXTENDED, a, c, val_map)?,
        Inst::SMulHi(a, c) => emit_mul_hi(b, OP_SMUL_EXTENDED, a, c, val_map)?,
        Inst::SMin(a, c) => emit_glsl_binary(b, GLSL_SMIN, b.ty_u32, a, c, val_map)?,
        Inst::SMax(a, c) => emit_glsl_binary(b, GLSL_SMAX, b.ty_u32, a, c, val_map)?,
        Inst::UMin(a, c) => emit_glsl_binary(b, GLSL_UMIN, b.ty_u32, a, c, val_map)?,
        Inst::UMax(a, c) => emit_glsl_binary(b, GLSL_UMAX, b.ty_u32, a, c, val_map)?,
        Inst::SAbs(a) => emit_glsl_unary(b, GLSL_SABS, b.ty_u32, a, val_map)?,
        Inst::Shl(a, c) => emit_binary(b, OP_SHIFT_LEFT_LOGICAL, b.ty_u32, a, c, val_map)?,
        Inst::ShrU(a, c) => emit_binary(b, OP_SHIFT_RIGHT_LOGICAL, b.ty_u32, a, c, val_map)?,
        Inst::ShrS(a, c) => emit_binary(b, OP_SHIFT_RIGHT_ARITHMETIC, b.ty_u32, a, c, val_map)?,
        Inst::BitFieldExtract {
            base,
            offset,
            count,
            signed,
        } => {
            let (lb, lo, lc) = (
                lookup_val(base, val_map)?,
                lookup_val(offset, val_map)?,
                lookup_val(count, val_map)?,
            );
            let id = b.alloc_id();
            let op = if signed {
                OP_BITFIELD_S_EXTRACT
            } else {
                OP_BITFIELD_U_EXTRACT
            };
            push_op(&mut b.body, op, &[b.ty_u32, id, lb, lo, lc]);
            id
        }
        Inst::BitFieldInsert {
            base,
            insert,
            offset,
            count,
        } => {
            let (lb, li, lo, lc) = (
                lookup_val(base, val_map)?,
                lookup_val(insert, val_map)?,
                lookup_val(offset, val_map)?,
                lookup_val(count, val_map)?,
            );
            let id = b.alloc_id();
            push_op(
                &mut b.body,
                OP_BITFIELD_INSERT,
                &[b.ty_u32, id, lb, li, lo, lc],
            );
            id
        }
        Inst::ConvertSToF(src) => emit_unary(b, OP_CONVERT_S_TO_F, b.ty_f32, src, val_map)?,
        Inst::ConvertUToF(src) => emit_unary(b, OP_CONVERT_U_TO_F, b.ty_f32, src, val_map)?,
        Inst::ConvertFToS(src) => emit_unary(b, OP_CONVERT_F_TO_S, b.ty_u32, src, val_map)?,
        Inst::ConvertFToU(src) => emit_unary(b, OP_CONVERT_F_TO_U, b.ty_u32, src, val_map)?,
        Inst::PackHalf2x16(lo, hi) => emit_pack_half_2x16(b, lo, hi, val_map)?,
        Inst::UnpackHalf2x16 { packed, high } => emit_unpack_half_2x16(b, packed, high, val_map)?,
        Inst::BitAnd(a, c) => emit_binary(b, OP_BITWISE_AND, b.ty_u32, a, c, val_map)?,
        Inst::BitOr(a, c) => emit_binary(b, OP_BITWISE_OR, b.ty_u32, a, c, val_map)?,
        Inst::BitXor(a, c) => emit_binary(b, OP_BITWISE_XOR, b.ty_u32, a, c, val_map)?,
        Inst::BitNot(a) => emit_unary(b, OP_NOT, b.ty_u32, a, val_map)?,
        Inst::BitReverse(a) => emit_unary(b, OP_BIT_REVERSE, b.ty_u32, a, val_map)?,
        Inst::BitCount(a) => emit_unary(b, OP_BIT_COUNT, b.ty_u32, a, val_map)?,
        Inst::FindUMsb(a) => emit_glsl_unary(b, GLSL_FIND_UMSB, b.ty_u32, a, val_map)?,
        Inst::FindSMsb(a) => emit_glsl_unary(b, GLSL_FIND_SMSB, b.ty_u32, a, val_map)?,
        Inst::LogicalNot(a) => emit_unary(b, OP_LOGICAL_NOT, b.ty_bool, a, val_map)?,
        Inst::LogicalAnd(a, c) => emit_binary(b, OP_LOGICAL_AND, b.ty_bool, a, c, val_map)?,
        Inst::LogicalOr(a, c) => emit_binary(b, OP_LOGICAL_OR, b.ty_bool, a, c, val_map)?,
        Inst::LogicalXor(a, c) => emit_binary(b, OP_LOGICAL_NOT_EQUAL, b.ty_bool, a, c, val_map)?,
        Inst::Select {
            cond,
            if_true,
            if_false,
            ty,
        } => {
            let (lc, lt, lf) = (
                lookup_val(cond, val_map)?,
                lookup_val(if_true, val_map)?,
                lookup_val(if_false, val_map)?,
            );
            let id = b.alloc_id();
            let ty_id = b.type_id(ty);
            push_op(&mut b.body, OP_SELECT, &[ty_id, id, lc, lt, lf]);
            id
        }
        Inst::CmpF32 {
            op,
            ordered,
            lhs,
            rhs,
        } => emit_binary(b, cmp_f32_opcode(op, ordered), b.ty_bool, lhs, rhs, val_map)?,
        Inst::CmpU32 {
            op,
            signed,
            lhs,
            rhs,
        } => {
            let spv_op = match (op, signed) {
                (CmpOp::Eq, _) => OP_IEQUAL,
                (CmpOp::Ne, _) => OP_INOT_EQUAL,
                (CmpOp::Lt, false) => OP_ULESS_THAN,
                (CmpOp::Lt, true) => OP_SLESS_THAN,
                (CmpOp::Le, false) => OP_ULESS_THAN_EQUAL,
                (CmpOp::Le, true) => OP_SLESS_THAN_EQUAL,
                (CmpOp::Gt, false) => OP_UGREATER_THAN,
                (CmpOp::Gt, true) => OP_SGREATER_THAN,
                (CmpOp::Ge, false) => OP_UGREATER_THAN_EQUAL,
                (CmpOp::Ge, true) => OP_SGREATER_THAN_EQUAL,
            };
            emit_binary(b, spv_op, b.ty_bool, lhs, rhs, val_map)?
        }
        Inst::BitcastU32ToF32(src) => emit_unary(b, OP_BITCAST, b.ty_f32, src, val_map)?,
        Inst::BitcastF32ToU32(src) => emit_unary(b, OP_BITCAST, b.ty_u32, src, val_map)?,
        _ => return Ok(None),
    };
    Ok(Some(res))
}

fn emit_pack_half_2x16(
    b: &mut SpirvBuilder,
    lo: ValueId,
    hi: ValueId,
    val_map: &BTreeMap<ValueId, u32>,
) -> Result<u32, ShaderError> {
    let (llo, lhi) = (lookup_val(lo, val_map)?, lookup_val(hi, val_map)?);
    let ty_v2f = b.ty_vec2_f32();
    let vec_id = b.alloc_id();
    let res_id = b.alloc_id();
    push_op(
        &mut b.body,
        OP_COMPOSITE_CONSTRUCT,
        &[ty_v2f, vec_id, llo, lhi],
    );
    push_op(
        &mut b.body,
        OP_EXT_INST,
        &[b.ty_u32, res_id, b.glsl_ext_id, GLSL_PACK_HALF_2X16, vec_id],
    );
    Ok(res_id)
}

fn emit_unpack_half_2x16(
    b: &mut SpirvBuilder,
    packed: ValueId,
    high: bool,
    val_map: &BTreeMap<ValueId, u32>,
) -> Result<u32, ShaderError> {
    let lp = lookup_val(packed, val_map)?;
    let ty_v2f = b.ty_vec2_f32();
    let vec_id = b.alloc_id();
    let res_id = b.alloc_id();
    push_op(
        &mut b.body,
        OP_EXT_INST,
        &[ty_v2f, vec_id, b.glsl_ext_id, GLSL_UNPACK_HALF_2X16, lp],
    );
    push_op(
        &mut b.body,
        OP_COMPOSITE_EXTRACT,
        &[b.ty_f32, res_id, vec_id, u32::from(high)],
    );
    Ok(res_id)
}
