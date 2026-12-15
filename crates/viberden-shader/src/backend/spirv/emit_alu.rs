//! SPIR-V 1.3 ALU, GLSL.std.450, and half-float pack/unpack instruction emission.

use std::collections::BTreeMap;

use crate::backend::spirv::emit::SpirvBuilder;
use crate::backend::spirv::emit_io::emit_extract_u32_partition;
use crate::backend::spirv::ops::{
    GLSL_CEIL, GLSL_COS, GLSL_EXP2, GLSL_FABS, GLSL_FIND_SMSB, GLSL_FIND_UMSB, GLSL_FLOOR,
    GLSL_FMA, GLSL_FMAX, GLSL_FMIN, GLSL_INVERSE_SQRT, GLSL_LOG2, GLSL_ROUND_EVEN, GLSL_SABS,
    GLSL_SIN, GLSL_SMAX, GLSL_SMIN, GLSL_SQRT, GLSL_TRUNC, GLSL_UMAX, GLSL_UMIN,
    GLSL_UNPACK_HALF_2X16, OP_BIT_COUNT, OP_BIT_REVERSE, OP_BITCAST, OP_BITFIELD_INSERT,
    OP_BITFIELD_S_EXTRACT, OP_BITFIELD_U_EXTRACT, OP_BITWISE_AND, OP_BITWISE_OR, OP_BITWISE_XOR,
    OP_COMPOSITE_EXTRACT, OP_CONVERT_F_TO_S, OP_CONVERT_F_TO_U, OP_CONVERT_S_TO_F,
    OP_CONVERT_U_TO_F, OP_EXT_INST, OP_FADD, OP_FDIV, OP_FMUL, OP_FNEGATE,
    OP_GROUP_NON_UNIFORM_ALL, OP_GROUP_NON_UNIFORM_ALL_EQUAL, OP_GROUP_NON_UNIFORM_ANY,
    OP_GROUP_NON_UNIFORM_BALLOT, OP_GROUP_NON_UNIFORM_SHUFFLE, OP_GROUP_NON_UNIFORM_SHUFFLE_DOWN,
    OP_GROUP_NON_UNIFORM_SHUFFLE_UP, OP_GROUP_NON_UNIFORM_SHUFFLE_XOR, OP_IADD, OP_IEQUAL, OP_IMUL,
    OP_INOT_EQUAL, OP_ISUB, OP_LOGICAL_AND, OP_LOGICAL_NOT, OP_LOGICAL_NOT_EQUAL, OP_LOGICAL_OR,
    OP_NOT, OP_SELECT, OP_SGREATER_THAN, OP_SGREATER_THAN_EQUAL, OP_SHIFT_LEFT_LOGICAL,
    OP_SHIFT_RIGHT_ARITHMETIC, OP_SHIFT_RIGHT_LOGICAL, OP_SLESS_THAN, OP_SLESS_THAN_EQUAL,
    OP_SMUL_EXTENDED, OP_UGREATER_THAN, OP_UGREATER_THAN_EQUAL, OP_ULESS_THAN, OP_ULESS_THAN_EQUAL,
    OP_UMUL_EXTENDED, SCOPE_SUBGROUP, cmp_f32_opcode, push_op,
};
use crate::backend::spirv::types::SpvCapabilities;
use crate::contract::ShaderError;
use crate::ir::{CmpOp, Inst, ShuffleMode, ValueId, VoteOp};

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
        } => emit_cmp_u32(b, op, signed, lhs, rhs, val_map)?,
        Inst::BitcastU32ToF32(src) => emit_unary(b, OP_BITCAST, b.ty_f32, src, val_map)?,
        Inst::BitcastF32ToU32(src) => emit_unary(b, OP_BITCAST, b.ty_u32, src, val_map)?,
        Inst::SubgroupVote { op, pred } => emit_subgroup_vote(b, op, pred, val_map)?,
        Inst::SubgroupBallot { pred } => emit_subgroup_ballot(b, pred, val_map)?,
        Inst::SubgroupShuffle {
            mode,
            value,
            lane_or_delta,
        } => emit_subgroup_shuffle(b, mode, value, lane_or_delta, val_map)?,
        _ => return Ok(None),
    };
    Ok(Some(res))
}

fn emit_cmp_u32(
    b: &mut SpirvBuilder<'_>,
    op: CmpOp,
    signed: bool,
    lhs: ValueId,
    rhs: ValueId,
    val_map: &BTreeMap<ValueId, u32>,
) -> Result<u32, ShaderError> {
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
    emit_binary(b, spv_op, b.ty_bool, lhs, rhs, val_map)
}

fn emit_subgroup_vote(
    b: &mut SpirvBuilder<'_>,
    op: VoteOp,
    pred: ValueId,
    val_map: &BTreeMap<ValueId, u32>,
) -> Result<u32, ShaderError> {
    let lp = lookup_val(pred, val_map)?;
    let scope = b.const_u32(SCOPE_SUBGROUP);
    if b.device_caps.subgroup_size <= 32 {
        b.capabilities
            .enable(SpvCapabilities::GROUP_NON_UNIFORM_VOTE);
        let spv_op = match op {
            VoteOp::All => OP_GROUP_NON_UNIFORM_ALL,
            VoteOp::Any => OP_GROUP_NON_UNIFORM_ANY,
            VoteOp::Eq => OP_GROUP_NON_UNIFORM_ALL_EQUAL,
        };
        let res = b.alloc_id();
        push_op(&mut b.body, spv_op, &[b.ty_bool, res, scope, lp]);
        return Ok(res);
    }
    // Wave64+: emulate 32-lane guest warp vote via partitioned ballot.
    b.capabilities
        .enable(SpvCapabilities::GROUP_NON_UNIFORM_BALLOT);
    let true_id = b.const_bool(true);
    let active_vec = b.alloc_id();
    push_op(
        &mut b.body,
        OP_GROUP_NON_UNIFORM_BALLOT,
        &[b.ty_vec4_u32, active_vec, scope, true_id],
    );
    let active_mask = emit_extract_u32_partition(b, active_vec)?;
    let ballot_vec = b.alloc_id();
    push_op(
        &mut b.body,
        OP_GROUP_NON_UNIFORM_BALLOT,
        &[b.ty_vec4_u32, ballot_vec, scope, lp],
    );
    let vote_mask = emit_extract_u32_partition(b, ballot_vec)?;
    let zero = b.const_u32(0);
    let res = match op {
        VoteOp::All => {
            let masked = spv_bin(b, OP_BITWISE_AND, b.ty_u32, vote_mask, active_mask);
            spv_bin(b, OP_IEQUAL, b.ty_bool, masked, active_mask)
        }
        VoteOp::Any => {
            let masked = spv_bin(b, OP_BITWISE_AND, b.ty_u32, vote_mask, active_mask);
            spv_bin(b, OP_INOT_EQUAL, b.ty_bool, masked, zero)
        }
        VoteOp::Eq => {
            let diff = spv_bin(b, OP_BITWISE_XOR, b.ty_u32, vote_mask, active_mask);
            let all_true = spv_bin(b, OP_IEQUAL, b.ty_bool, diff, zero);
            let all_false = spv_bin(b, OP_IEQUAL, b.ty_bool, diff, active_mask);
            spv_bin(b, OP_LOGICAL_OR, b.ty_bool, all_true, all_false)
        }
    };
    Ok(res)
}

fn emit_subgroup_ballot(
    b: &mut SpirvBuilder<'_>,
    pred: ValueId,
    val_map: &BTreeMap<ValueId, u32>,
) -> Result<u32, ShaderError> {
    let lp = lookup_val(pred, val_map)?;
    b.capabilities
        .enable(SpvCapabilities::GROUP_NON_UNIFORM_BALLOT);
    let scope = b.const_u32(SCOPE_SUBGROUP);
    let ballot_vec = b.alloc_id();
    push_op(
        &mut b.body,
        OP_GROUP_NON_UNIFORM_BALLOT,
        &[b.ty_vec4_u32, ballot_vec, scope, lp],
    );
    emit_extract_u32_partition(b, ballot_vec)
}

fn emit_subgroup_shuffle(
    b: &mut SpirvBuilder<'_>,
    mode: ShuffleMode,
    value: ValueId,
    lane_or_delta: ValueId,
    val_map: &BTreeMap<ValueId, u32>,
) -> Result<u32, ShaderError> {
    let lv = lookup_val(value, val_map)?;
    let la = lookup_val(lane_or_delta, val_map)?;
    let scope = b.const_u32(SCOPE_SUBGROUP);
    let spv_op = match mode {
        ShuffleMode::Idx => {
            b.capabilities
                .enable(SpvCapabilities::GROUP_NON_UNIFORM_SHUFFLE);
            OP_GROUP_NON_UNIFORM_SHUFFLE
        }
        ShuffleMode::Bfly => {
            b.capabilities
                .enable(SpvCapabilities::GROUP_NON_UNIFORM_SHUFFLE);
            OP_GROUP_NON_UNIFORM_SHUFFLE_XOR
        }
        ShuffleMode::Up => {
            b.capabilities
                .enable(SpvCapabilities::GROUP_NON_UNIFORM_SHUFFLE_RELATIVE);
            OP_GROUP_NON_UNIFORM_SHUFFLE_UP
        }
        ShuffleMode::Down => {
            b.capabilities
                .enable(SpvCapabilities::GROUP_NON_UNIFORM_SHUFFLE_RELATIVE);
            OP_GROUP_NON_UNIFORM_SHUFFLE_DOWN
        }
    };
    let res = b.alloc_id();
    push_op(&mut b.body, spv_op, &[b.ty_u32, res, scope, lv, la]);
    Ok(res)
}

fn spv_bin(b: &mut SpirvBuilder<'_>, op: u16, ty: u32, a: u32, c: u32) -> u32 {
    let id = b.alloc_id();
    push_op(&mut b.body, op, &[ty, id, a, c]);
    id
}

fn spv_sel(b: &mut SpirvBuilder<'_>, ty: u32, cond: u32, t: u32, f: u32) -> u32 {
    let id = b.alloc_id();
    push_op(&mut b.body, OP_SELECT, &[ty, id, cond, t, f]);
    id
}

/// Exact bitwise IEEE-754 F32 -> F16 Round-to-Nearest-Even (RN) conversion (`D-W17-2`).
///
/// Handles subnormals, ties-to-even, overflow to `±Inf`, `-0.0` sign preservation, and NaN
/// quiet-bit preservation identically across AMD, NVIDIA, and lavapipe without extra extensions.
fn emit_f32_to_f16_rn(b: &mut SpirvBuilder<'_>, f32_id: u32) -> u32 {
    let u32_ty = b.ty_u32;
    let bool_ty = b.ty_bool;
    let bits = b.alloc_id();
    push_op(&mut b.body, OP_BITCAST, &[u32_ty, bits, f32_id]);

    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let c13 = b.const_u32(13);
    let c16 = b.const_u32(16);
    let c23 = b.const_u32(23);
    let c_sub_min_exp = b.const_u32(102);
    let c_sub_max_exp = b.const_u32(112);
    let c_sub_shift_base = b.const_u32(126);
    let c_sign_mask = b.const_u32(0x8000);
    let c_abs_mask = b.const_u32(0x7FFF_FFFF);
    let c_bias_diff = b.const_u32(0x3800_0000);
    let c_round_half_m1 = b.const_u32(0x0FFF);
    let c_frac_mask = b.const_u32(0x007F_FFFF);
    let c_imp_one = b.const_u32(0x0080_0000);
    let c_zero_thresh = b.const_u32(0x3300_0000);
    let c_min_norm = b.const_u32(0x3880_0000);
    let c_ovf_thresh = b.const_u32(0x477F_F000);
    let c_f16_inf = b.const_u32(0x7C00);
    let c_f32_inf = b.const_u32(0x7F80_0000);
    let c_nan_mask = b.const_u32(0x03FF);
    let c_qnan_tag = b.const_u32(0x7E00);

    let sign_shift = spv_bin(b, OP_SHIFT_RIGHT_LOGICAL, u32_ty, bits, c16);
    let sign = spv_bin(b, OP_BITWISE_AND, u32_ty, sign_shift, c_sign_mask);
    let abs = spv_bin(b, OP_BITWISE_AND, u32_ty, bits, c_abs_mask);

    // Normal path: 0x3880_0000 <= abs < 0x477F_F000.
    let shifted = spv_bin(b, OP_ISUB, u32_ty, abs, c_bias_diff);
    let half_base = spv_bin(b, OP_SHIFT_RIGHT_LOGICAL, u32_ty, shifted, c13);
    let lsb = spv_bin(b, OP_BITWISE_AND, u32_ty, half_base, c1);
    let round_bias = spv_bin(b, OP_IADD, u32_ty, c_round_half_m1, lsb);
    let rounded = spv_bin(b, OP_IADD, u32_ty, shifted, round_bias);
    let normal_res = spv_bin(b, OP_SHIFT_RIGHT_LOGICAL, u32_ty, rounded, c13);

    // Subnormal / underflow path: abs < 0x3880_0000 (exp clamped to 102..=112 so shift is in 14..=24).
    let exp_f32 = spv_bin(b, OP_SHIFT_RIGHT_LOGICAL, u32_ty, abs, c23);
    let clamped_lo = b.alloc_id();
    push_op(
        &mut b.body,
        OP_EXT_INST,
        &[
            u32_ty,
            clamped_lo,
            b.glsl_ext_id,
            GLSL_UMAX,
            exp_f32,
            c_sub_min_exp,
        ],
    );
    let clamped_exp = b.alloc_id();
    push_op(
        &mut b.body,
        OP_EXT_INST,
        &[
            u32_ty,
            clamped_exp,
            b.glsl_ext_id,
            GLSL_UMIN,
            clamped_lo,
            c_sub_max_exp,
        ],
    );
    let shift = spv_bin(b, OP_ISUB, u32_ty, c_sub_shift_base, clamped_exp);
    let frac = spv_bin(b, OP_BITWISE_AND, u32_ty, abs, c_frac_mask);
    let mant = spv_bin(b, OP_BITWISE_OR, u32_ty, frac, c_imp_one);
    let sub_base = spv_bin(b, OP_SHIFT_RIGHT_LOGICAL, u32_ty, mant, shift);
    let shift_m1 = spv_bin(b, OP_ISUB, u32_ty, shift, c1);
    let half_bit = spv_bin(b, OP_SHIFT_LEFT_LOGICAL, u32_ty, c1, shift_m1);
    let one_shl = spv_bin(b, OP_SHIFT_LEFT_LOGICAL, u32_ty, c1, shift);
    let rem_mask = spv_bin(b, OP_ISUB, u32_ty, one_shl, c1);
    let rem = spv_bin(b, OP_BITWISE_AND, u32_ty, mant, rem_mask);
    let rem_gt = spv_bin(b, OP_UGREATER_THAN, bool_ty, rem, half_bit);
    let rem_eq = spv_bin(b, OP_IEQUAL, bool_ty, rem, half_bit);
    let sub_lsb = spv_bin(b, OP_BITWISE_AND, u32_ty, sub_base, c1);
    let sub_odd = spv_bin(b, OP_INOT_EQUAL, bool_ty, sub_lsb, c0);
    let tie_odd = spv_bin(b, OP_LOGICAL_AND, bool_ty, rem_eq, sub_odd);
    let round_up = spv_bin(b, OP_LOGICAL_OR, bool_ty, rem_gt, tie_odd);
    let inc = spv_sel(b, u32_ty, round_up, c1, c0);
    let sub_rounded = spv_bin(b, OP_IADD, u32_ty, sub_base, inc);
    let is_zero = spv_bin(b, OP_ULESS_THAN_EQUAL, bool_ty, abs, c_zero_thresh);
    let sub_or_zero = spv_sel(b, u32_ty, is_zero, c0, sub_rounded);

    // NaN / Inf / overflow selection.
    let is_sub = spv_bin(b, OP_ULESS_THAN, bool_ty, abs, c_min_norm);
    let fin = spv_sel(b, u32_ty, is_sub, sub_or_zero, normal_res);
    let is_ovf = spv_bin(b, OP_UGREATER_THAN_EQUAL, bool_ty, abs, c_ovf_thresh);
    let inf_or_fin = spv_sel(b, u32_ty, is_ovf, c_f16_inf, fin);
    let is_nan = spv_bin(b, OP_UGREATER_THAN, bool_ty, abs, c_f32_inf);
    let nan_pay = spv_bin(b, OP_SHIFT_RIGHT_LOGICAL, u32_ty, abs, c13);
    let nan_low = spv_bin(b, OP_BITWISE_AND, u32_ty, nan_pay, c_nan_mask);
    let nan_val = spv_bin(b, OP_BITWISE_OR, u32_ty, c_qnan_tag, nan_low);
    let mag = spv_sel(b, u32_ty, is_nan, nan_val, inf_or_fin);
    spv_bin(b, OP_BITWISE_OR, u32_ty, sign, mag)
}

fn emit_pack_half_2x16(
    b: &mut SpirvBuilder,
    lo: ValueId,
    hi: ValueId,
    val_map: &BTreeMap<ValueId, u32>,
) -> Result<u32, ShaderError> {
    let (llo, lhi) = (lookup_val(lo, val_map)?, lookup_val(hi, val_map)?);
    let h_lo = emit_f32_to_f16_rn(b, llo);
    let h_hi = emit_f32_to_f16_rn(b, lhi);
    let c16 = b.const_u32(16);
    let hi_shifted = spv_bin(b, OP_SHIFT_LEFT_LOGICAL, b.ty_u32, h_hi, c16);
    Ok(spv_bin(b, OP_BITWISE_OR, b.ty_u32, h_lo, hi_shifted))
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

#[cfg(test)]
mod tests {
    use crate::backend::spirv::emit_spirv;
    use crate::backend::spirv::ops::{GLSL_UMAX, GLSL_UMIN, OP_EXT_INST, OP_SELECT};
    use crate::contract::{DeviceCaps, ShaderStage};
    use crate::ir::{Inst, IrProgram, IrType};

    fn parse_ops(words: &[u32]) -> Vec<(u16, Vec<u32>)> {
        let mut out = Vec::new();
        let mut i = 5;
        while i < words.len() {
            let w = words[i];
            let wc = (w >> 16) as usize;
            let op = (w & 0xFFFF) as u16;
            let start = i.saturating_add(1);
            let end = i.saturating_add(wc);
            out.push((op, words[start..end].to_vec()));
            i = end;
        }
        out
    }

    #[test]
    fn pack_half_2x16_emits_exact_bitwise_rn_without_glsl_pack_half() {
        let mut prog = IrProgram::new(ShaderStage::Compute);
        let b0 = prog.new_block();
        let a = prog.emit(b0, Some(IrType::F32), Inst::ConstF32(1.5_f32.to_bits()));
        let c = prog.emit(b0, Some(IrType::F32), Inst::ConstF32((-0.0_f32).to_bits()));
        let _packed = prog.emit(b0, Some(IrType::U32), Inst::PackHalf2x16(a, c));
        prog.emit(b0, None, Inst::Return);

        let spv = emit_spirv(&prog, &DeviceCaps::default()).unwrap();
        let ops = parse_ops(&spv);
        // Must NOT emit GLSL.std.450 PackHalf2x16 (ext inst 58).
        assert!(
            !ops.iter()
                .any(|(op, args)| *op == OP_EXT_INST && args.get(3) == Some(&58))
        );
        // Must emit GLSL UMax (102) and UMin (112) clamping subnormal shift to 14..=24.
        let umax_cnt = ops
            .iter()
            .filter(|(op, args)| *op == OP_EXT_INST && args.get(3) == Some(&GLSL_UMAX))
            .count();
        assert_eq!(umax_cnt, 2);
        let umin_cnt = ops
            .iter()
            .filter(|(op, args)| *op == OP_EXT_INST && args.get(3) == Some(&GLSL_UMIN))
            .count();
        assert_eq!(umin_cnt, 2);
        let sel_cnt = ops.iter().filter(|(op, _)| *op == OP_SELECT).count();
        assert!(sel_cnt >= 10, "expected >= 10 OpSelects, got {sel_cnt}");
    }
}
