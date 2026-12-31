//! SPIR-V 1.3 ALU, GLSL.std.450, and half-float pack/unpack instruction emission.

use std::collections::BTreeMap;

use crate::backend::spirv::emit::{SpirvBuilder, VarKey};
use crate::backend::spirv::emit_io::emit_extract_u32_partition;
use crate::backend::spirv::ops::{
    DEC_NO_CONTRACTION, GLSL_CEIL, GLSL_COS, GLSL_EXP2, GLSL_FABS, GLSL_FIND_SMSB, GLSL_FIND_UMSB,
    GLSL_FLOOR, GLSL_FMA, GLSL_INVERSE_SQRT, GLSL_LOG2, GLSL_NMAX, GLSL_NMIN, GLSL_ROUND_EVEN,
    GLSL_SIN, GLSL_SMAX, GLSL_SMIN, GLSL_SQRT, GLSL_TRUNC, GLSL_UMAX, GLSL_UMIN,
    GLSL_UNPACK_HALF_2X16, OP_BIT_COUNT, OP_BIT_REVERSE, OP_BITCAST, OP_BITFIELD_INSERT,
    OP_BITFIELD_S_EXTRACT, OP_BITFIELD_U_EXTRACT, OP_BITWISE_AND, OP_BITWISE_OR, OP_BITWISE_XOR,
    OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_COMPOSITE_CONSTRUCT, OP_COMPOSITE_EXTRACT,
    OP_CONVERT_F_TO_S, OP_CONVERT_F_TO_U, OP_CONVERT_S_TO_F, OP_CONVERT_U_TO_F, OP_DECORATE,
    OP_DPDX_FINE, OP_DPDY_FINE, OP_EXT_INST, OP_F_CONVERT, OP_FADD, OP_FDIV, OP_FMUL, OP_FNEGATE,
    OP_FUNCTION, OP_FUNCTION_CALL, OP_FUNCTION_END, OP_FUNCTION_PARAMETER,
    OP_GROUP_NON_UNIFORM_ALL, OP_GROUP_NON_UNIFORM_ALL_EQUAL, OP_GROUP_NON_UNIFORM_ANY,
    OP_GROUP_NON_UNIFORM_BALLOT, OP_GROUP_NON_UNIFORM_SHUFFLE, OP_GROUP_NON_UNIFORM_SHUFFLE_DOWN,
    OP_GROUP_NON_UNIFORM_SHUFFLE_UP, OP_GROUP_NON_UNIFORM_SHUFFLE_XOR, OP_IADD, OP_IEQUAL, OP_IMUL,
    OP_INOT_EQUAL, OP_ISUB, OP_LABEL, OP_LOAD, OP_LOGICAL_AND, OP_LOGICAL_NOT,
    OP_LOGICAL_NOT_EQUAL, OP_LOGICAL_OR, OP_LOOP_MERGE, OP_NOT, OP_PHI, OP_RETURN_VALUE, OP_SELECT,
    OP_SELECTION_MERGE, OP_SGREATER_THAN, OP_SGREATER_THAN_EQUAL, OP_SHIFT_LEFT_LOGICAL,
    OP_SHIFT_RIGHT_ARITHMETIC, OP_SHIFT_RIGHT_LOGICAL, OP_SLESS_THAN, OP_SLESS_THAN_EQUAL,
    OP_SMUL_EXTENDED, OP_TYPE_FUNCTION, OP_UGREATER_THAN, OP_UGREATER_THAN_EQUAL, OP_ULESS_THAN,
    OP_ULESS_THAN_EQUAL, OP_UMUL_EXTENDED, SCOPE_SUBGROUP, cmp_f32_opcode, push_op,
};
use crate::backend::spirv::types::SpvCapabilities;
use crate::contract::{ShaderError, ShaderStage};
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

/// Keeps the driver from merging this operation with its neighbours. The guest rounds after every
/// instruction, so two programs that share the math of a position get the same depth, and games
/// draw with an equal-depth test over a depth pass that ran another program.
fn round_alone(b: &mut SpirvBuilder<'_>, id: u32) -> u32 {
    push_op(&mut b.annotations, OP_DECORATE, &[id, DEC_NO_CONTRACTION]);
    id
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

#[expect(clippy::too_many_lines, reason = "one arm per ALU instruction")]
pub(super) fn emit_alu_inst(
    b: &mut SpirvBuilder<'_>,
    inst: &Inst,
    val_map: &BTreeMap<ValueId, u32>,
) -> Result<Option<u32>, ShaderError> {
    let res = match *inst {
        Inst::FAdd(a, c) => {
            let sum = emit_binary(b, OP_FADD, b.ty_f32, a, c, val_map)?;
            round_alone(b, sum)
        }
        Inst::FMul(a, c) => {
            let product = emit_binary(b, OP_FMUL, b.ty_f32, a, c, val_map)?;
            round_alone(b, product)
        }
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
            round_alone(b, id)
        }
        Inst::FNeg(a) => emit_unary(b, OP_FNEGATE, b.ty_f32, a, val_map)?,
        Inst::FAbs(a) => emit_glsl_unary(b, GLSL_FABS, b.ty_f32, a, val_map)?,
        Inst::FDdxFine(a) | Inst::FDdyFine(a) => {
            if b.stage != ShaderStage::Fragment {
                return Err(ShaderError::InvalidSpirv {
                    word_offset: 0,
                    reason: "derivatives only valid in fragment stage",
                });
            }
            b.capabilities.enable(SpvCapabilities::DERIVATIVE_CONTROL);
            let op = if matches!(inst, Inst::FDdxFine(_)) {
                OP_DPDX_FINE
            } else {
                OP_DPDY_FINE
            };
            emit_unary(b, op, b.ty_f32, a, val_map)?
        }
        Inst::FSqrt(a) => emit_glsl_unary(b, GLSL_SQRT, b.ty_f32, a, val_map)?,
        Inst::FInvSqrt(a) => emit_glsl_unary(b, GLSL_INVERSE_SQRT, b.ty_f32, a, val_map)?,
        Inst::FSin(a) => emit_glsl_unary(b, GLSL_SIN, b.ty_f32, a, val_map)?,
        Inst::FCos(a) => emit_glsl_unary(b, GLSL_COS, b.ty_f32, a, val_map)?,
        Inst::FExp2(a) => emit_glsl_unary(b, GLSL_EXP2, b.ty_f32, a, val_map)?,
        Inst::FLog2(a) => emit_glsl_unary(b, GLSL_LOG2, b.ty_f32, a, val_map)?,
        // Maxwell/Ampere FMNMX and .SAT return the non-NaN operand (NaN saturates to +0.0).
        // GLSL.std.450 NMin/NMax guarantee non-NaN selection, whereas FMin/FMax leave NaN undefined.
        Inst::FMin(a, c) => emit_glsl_binary(b, GLSL_NMIN, b.ty_f32, a, c, val_map)?,
        Inst::FMax(a, c) => emit_glsl_binary(b, GLSL_NMAX, b.ty_f32, a, c, val_map)?,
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
        // Lower signed 32-bit absolute value via branchless two's-complement arithmetic
        // `(a ^ (a >>s 31)) - (a >>s 31)` instead of `GLSL.std.450 SAbs` on `OpTypeInt 32 0`.
        // Bit-exact for all 2^32 values (including `i32::MIN`, matching hardware `IABS`) and avoids
        // an NVIDIA Blackwell Vulkan driver miscompilation of `OpExtInst %uint SAbs` that faults
        // with `Invalid Instruction Pointer`.
        Inst::SAbs(a) => {
            let la = lookup_val(a, val_map)?;
            let c31 = b.const_u32(31);
            let mask = b.alloc_id();
            push_op(
                &mut b.body,
                OP_SHIFT_RIGHT_ARITHMETIC,
                &[b.ty_u32, mask, la, c31],
            );
            let xored = b.alloc_id();
            push_op(&mut b.body, OP_BITWISE_XOR, &[b.ty_u32, xored, la, mask]);
            let res = b.alloc_id();
            push_op(&mut b.body, OP_ISUB, &[b.ty_u32, res, xored, mask]);
            res
        }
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
        Inst::TensorMulAdd168 {
            a,
            b: b_src,
            c,
            depth,
            src_c_f32,
            dst_f32,
        } => emit_tensor_mul_add_168(b, a, b_src, c, depth, src_c_f32, dst_f32, val_map)?,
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

fn emit_pack_half_pair_ids(b: &mut SpirvBuilder<'_>, llo: u32, lhi: u32) -> u32 {
    if b.device_caps.supports_float16 {
        b.capabilities.enable(SpvCapabilities::FLOAT16);
        let ty_f16 = b.ty_f16();
        let ty_v2h = b.ty_vec2_f16();
        let h_lo = b.alloc_id();
        push_op(&mut b.body, OP_F_CONVERT, &[ty_f16, h_lo, llo]);
        let h_hi = b.alloc_id();
        push_op(&mut b.body, OP_F_CONVERT, &[ty_f16, h_hi, lhi]);
        let v2h = b.alloc_id();
        push_op(
            &mut b.body,
            OP_COMPOSITE_CONSTRUCT,
            &[ty_v2h, v2h, h_lo, h_hi],
        );
        let res = b.alloc_id();
        push_op(&mut b.body, OP_BITCAST, &[b.ty_u32, res, v2h]);
        return res;
    }
    let h_lo = emit_f32_to_f16_rn(b, llo);
    let h_hi = emit_f32_to_f16_rn(b, lhi);
    let c16 = b.const_u32(16);
    let hi_shifted = spv_bin(b, OP_SHIFT_LEFT_LOGICAL, b.ty_u32, h_hi, c16);
    spv_bin(b, OP_BITWISE_OR, b.ty_u32, h_lo, hi_shifted)
}

fn emit_pack_half_2x16(
    b: &mut SpirvBuilder,
    lo: ValueId,
    hi: ValueId,
    val_map: &BTreeMap<ValueId, u32>,
) -> Result<u32, ShaderError> {
    let (llo, lhi) = (lookup_val(lo, val_map)?, lookup_val(hi, val_map)?);
    Ok(emit_pack_half_pair_ids(b, llo, lhi))
}

/// Emits one shared `OpFunction(DontInline)` helper implementing Ampere `HMMA.1688` / `HMMA.16816`.
///
/// Keeping the shuffle/unpack/FMA loop out-of-line avoids blowing out SPIR-V size, compiler time,
/// and GPU instruction cache on DLSS / tensor compute shaders with hundreds of HMMA instructions.
#[expect(
    clippy::too_many_lines,
    reason = "one straight-line SPIR-V helper function"
)]
pub(super) fn emit_hmma_168_helper(b: &mut SpirvBuilder<'_>) -> Result<u32, ShaderError> {
    b.capabilities.enable(SpvCapabilities::GROUP_NON_UNIFORM);
    b.capabilities
        .enable(SpvCapabilities::GROUP_NON_UNIFORM_SHUFFLE);
    let lane_var = b.declare_io_var(VarKey::InputSubgroupLocalInvocationId)?;

    let ty_u32 = b.ty_u32;
    let ty_float = b.ty_f32;
    let ty_bool = b.ty_bool;
    let ty_v2f = b.ty_vec2_f32();
    let ty_v4f = b.ty_vec4_f32;

    let ty_hmma_fn = b.alloc_id();
    push_op(
        &mut b.types_consts_vars,
        OP_TYPE_FUNCTION,
        &[
            ty_hmma_fn, ty_v4f, ty_u32, ty_u32, ty_u32, ty_u32, ty_u32, ty_u32, ty_u32, ty_u32,
            ty_u32, ty_u32, ty_u32,
        ],
    );

    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let c2 = b.const_u32(2);
    let c3 = b.const_u32(3);
    let c4 = b.const_u32(4);
    let c8 = b.const_u32(8);
    let c_mask_warp = b.const_u32(0xFFFF_FFE0);
    let c_mask_row = b.const_u32(0x1C);
    let scope_sub = b.const_u32(SCOPE_SUBGROUP);
    let zero_f = b.const_f32(0.0_f32.to_bits());

    let fn_id = b.alloc_id();
    // FunctionControlMask::DontInline (0x2).
    push_op(&mut b.body, OP_FUNCTION, &[ty_v4f, fn_id, 2, ty_hmma_fn]);
    let mut params = [0u32; 11];
    for p in &mut params {
        let id = b.alloc_id();
        push_op(&mut b.body, OP_FUNCTION_PARAMETER, &[ty_u32, id]);
        *p = id;
    }
    let [a0, a1, a2, a3, b0, b1, c0_p, c1_p, c2_p, c3_p, flags] = params;

    let lbl_entry = b.alloc_id();
    let lbl_loop_hdr = b.alloc_id();
    let lbl_loop_body = b.alloc_id();
    let lbl_mid_round = b.alloc_id();
    let lbl_mid_merge = b.alloc_id();
    let lbl_loop_cont = b.alloc_id();
    let lbl_loop_merge = b.alloc_id();
    let lbl_pack_dst = b.alloc_id();
    let lbl_ret_merge = b.alloc_id();

    let pair_next = b.alloc_id();
    let m0 = b.alloc_id();
    let m1 = b.alloc_id();
    let m2 = b.alloc_id();
    let m3 = b.alloc_id();

    // Entry block: decode lane coordinates, flags, and initial accumulator C.
    push_op(&mut b.body, OP_LABEL, &[lbl_entry]);
    let lane = b.alloc_id();
    push_op(&mut b.body, OP_LOAD, &[ty_u32, lane, lane_var]);
    let warp_base = spv_bin(b, OP_BITWISE_AND, ty_u32, lane, c_mask_warp);
    let row_in_warp = spv_bin(b, OP_BITWISE_AND, ty_u32, lane, c_mask_row);
    let row_base = spv_bin(b, OP_BITWISE_OR, ty_u32, warp_base, row_in_warp);
    let col_part = spv_bin(b, OP_BITWISE_AND, ty_u32, lane, c3);
    let col_shifted = spv_bin(b, OP_SHIFT_LEFT_LOGICAL, ty_u32, col_part, c3);
    let col_base = spv_bin(b, OP_BITWISE_OR, ty_u32, warp_base, col_shifted);

    let deep_bit = spv_bin(b, OP_BITWISE_AND, ty_u32, flags, c1);
    let is_deep = spv_bin(b, OP_INOT_EQUAL, ty_bool, deep_bit, c0);
    let pair_count = spv_sel(b, ty_u32, is_deep, c8, c4);
    let c_f32_bit = spv_bin(b, OP_BITWISE_AND, ty_u32, flags, c2);
    let is_c_f32 = spv_bin(b, OP_INOT_EQUAL, ty_bool, c_f32_bit, c0);
    let dst_f32_bit = spv_bin(b, OP_BITWISE_AND, ty_u32, flags, c4);
    let is_dst_f32 = spv_bin(b, OP_INOT_EQUAL, ty_bool, dst_f32_bit, c0);
    let f16_acc_bit = spv_bin(b, OP_BITWISE_AND, ty_u32, flags, c8);
    let is_f16_acc = spv_bin(b, OP_INOT_EQUAL, ty_bool, f16_acc_bit, c0);

    let mut c_f32 = [0u32; 4];
    for (dst_id, src_u) in c_f32.iter_mut().zip([c0_p, c1_p, c2_p, c3_p]) {
        let id = b.alloc_id();
        push_op(&mut b.body, OP_BITCAST, &[ty_float, id, src_u]);
        *dst_id = id;
    }
    let c0_v2 = b.alloc_id();
    push_op(
        &mut b.body,
        OP_EXT_INST,
        &[ty_v2f, c0_v2, b.glsl_ext_id, GLSL_UNPACK_HALF_2X16, c0_p],
    );
    let c1_v2 = b.alloc_id();
    push_op(
        &mut b.body,
        OP_EXT_INST,
        &[ty_v2f, c1_v2, b.glsl_ext_id, GLSL_UNPACK_HALF_2X16, c1_p],
    );
    let mut init_acc = [0u32; 4];
    for ((i, slot), &c_val) in init_acc.iter_mut().enumerate().zip(&c_f32) {
        let vec_id = if i < 2 { c0_v2 } else { c1_v2 };
        let comp = u32::try_from(i & 1).unwrap_or(0);
        let h_val = b.alloc_id();
        push_op(
            &mut b.body,
            OP_COMPOSITE_EXTRACT,
            &[ty_float, h_val, vec_id, comp],
        );
        *slot = spv_sel(b, ty_float, is_c_f32, c_val, h_val);
    }
    push_op(&mut b.body, OP_BRANCH, &[lbl_loop_hdr]);

    // Loop header: iterate pair in 0..pair_count (4 for HMMA.1688, 8 for HMMA.16816).
    push_op(&mut b.body, OP_LABEL, &[lbl_loop_hdr]);
    let pair = b.alloc_id();
    push_op(
        &mut b.body,
        OP_PHI,
        &[ty_u32, pair, c0, lbl_entry, pair_next, lbl_loop_cont],
    );
    let acc0 = b.alloc_id();
    push_op(
        &mut b.body,
        OP_PHI,
        &[ty_float, acc0, init_acc[0], lbl_entry, m0, lbl_loop_cont],
    );
    let acc1 = b.alloc_id();
    push_op(
        &mut b.body,
        OP_PHI,
        &[ty_float, acc1, init_acc[1], lbl_entry, m1, lbl_loop_cont],
    );
    let acc2 = b.alloc_id();
    push_op(
        &mut b.body,
        OP_PHI,
        &[ty_float, acc2, init_acc[2], lbl_entry, m2, lbl_loop_cont],
    );
    let acc3 = b.alloc_id();
    push_op(
        &mut b.body,
        OP_PHI,
        &[ty_float, acc3, init_acc[3], lbl_entry, m3, lbl_loop_cont],
    );
    let loop_cond = spv_bin(b, OP_ULESS_THAN, ty_bool, pair, pair_count);
    // LoopControlMask::DontUnroll (0x2).
    push_op(
        &mut b.body,
        OP_LOOP_MERGE,
        &[lbl_loop_merge, lbl_loop_cont, 2],
    );
    push_op(
        &mut b.body,
        OP_BRANCH_CONDITIONAL,
        &[loop_cond, lbl_loop_body, lbl_loop_merge],
    );

    // Loop body: shuffle A/B pairs across the 32-lane warp and execute 8 FMAs.
    push_op(&mut b.body, OP_LABEL, &[lbl_loop_body]);
    let step = spv_bin(b, OP_BITWISE_AND, ty_u32, pair, c3);
    let a_lane = spv_bin(b, OP_IADD, ty_u32, row_base, step);
    let b_lane0 = spv_bin(b, OP_IADD, ty_u32, col_base, step);
    let b_lane1 = spv_bin(b, OP_IADD, ty_u32, b_lane0, c4);
    let use_hi = spv_bin(b, OP_UGREATER_THAN_EQUAL, ty_bool, pair, c4);
    let a_src0 = spv_sel(b, ty_u32, use_hi, a2, a0);
    let a_src1 = spv_sel(b, ty_u32, use_hi, a3, a1);
    let b_src = spv_sel(b, ty_u32, use_hi, b1, b0);

    let a_row0 = b.alloc_id();
    push_op(
        &mut b.body,
        OP_GROUP_NON_UNIFORM_SHUFFLE,
        &[ty_u32, a_row0, scope_sub, a_src0, a_lane],
    );
    let a_row1 = b.alloc_id();
    push_op(
        &mut b.body,
        OP_GROUP_NON_UNIFORM_SHUFFLE,
        &[ty_u32, a_row1, scope_sub, a_src1, a_lane],
    );
    let b_col0 = b.alloc_id();
    push_op(
        &mut b.body,
        OP_GROUP_NON_UNIFORM_SHUFFLE,
        &[ty_u32, b_col0, scope_sub, b_src, b_lane0],
    );
    let b_col1 = b.alloc_id();
    push_op(
        &mut b.body,
        OP_GROUP_NON_UNIFORM_SHUFFLE,
        &[ty_u32, b_col1, scope_sub, b_src, b_lane1],
    );

    let mut unpack2 = |src: u32| -> (u32, u32) {
        let v2 = b.alloc_id();
        push_op(
            &mut b.body,
            OP_EXT_INST,
            &[ty_v2f, v2, b.glsl_ext_id, GLSL_UNPACK_HALF_2X16, src],
        );
        let lo = b.alloc_id();
        let hi = b.alloc_id();
        push_op(&mut b.body, OP_COMPOSITE_EXTRACT, &[ty_float, lo, v2, 0]);
        push_op(&mut b.body, OP_COMPOSITE_EXTRACT, &[ty_float, hi, v2, 1]);
        (lo, hi)
    };
    let (a0_lo, a0_hi) = unpack2(a_row0);
    let (a1_lo, a1_hi) = unpack2(a_row1);
    let (b0_lo, b0_hi) = unpack2(b_col0);
    let (b1_lo, b1_hi) = unpack2(b_col1);

    let mut fma = |x: u32, y: u32, z: u32| -> u32 {
        let id = b.alloc_id();
        push_op(
            &mut b.body,
            OP_EXT_INST,
            &[ty_float, id, b.glsl_ext_id, GLSL_FMA, x, y, z],
        );
        id
    };
    let t0 = fma(a0_lo, b0_lo, acc0);
    let t1 = fma(a0_lo, b1_lo, acc1);
    let t2 = fma(a1_lo, b0_lo, acc2);
    let t3 = fma(a1_lo, b1_lo, acc3);
    let u0 = fma(a0_hi, b0_hi, t0);
    let u1 = fma(a0_hi, b1_hi, t1);
    let u2 = fma(a1_hi, b0_hi, t2);
    let u3 = fma(a1_hi, b1_hi, t3);

    // For FP16 accumulation on HMMA.16816, round intermediate sums after the first 8 products.
    let is_pair3 = spv_bin(b, OP_IEQUAL, ty_bool, pair, c3);
    let f16_deep = spv_bin(b, OP_LOGICAL_AND, ty_bool, is_f16_acc, is_deep);
    let need_mid = spv_bin(b, OP_LOGICAL_AND, ty_bool, f16_deep, is_pair3);
    push_op(&mut b.body, OP_SELECTION_MERGE, &[lbl_mid_merge, 0]);
    push_op(
        &mut b.body,
        OP_BRANCH_CONDITIONAL,
        &[need_mid, lbl_mid_round, lbl_mid_merge],
    );

    push_op(&mut b.body, OP_LABEL, &[lbl_mid_round]);
    let p0_u = emit_pack_half_pair_ids(b, u0, u1);
    let p1_u = emit_pack_half_pair_ids(b, u2, u3);
    let (r0, r1) = {
        let v2 = b.alloc_id();
        push_op(
            &mut b.body,
            OP_EXT_INST,
            &[ty_v2f, v2, b.glsl_ext_id, GLSL_UNPACK_HALF_2X16, p0_u],
        );
        let lo = b.alloc_id();
        let hi = b.alloc_id();
        push_op(&mut b.body, OP_COMPOSITE_EXTRACT, &[ty_float, lo, v2, 0]);
        push_op(&mut b.body, OP_COMPOSITE_EXTRACT, &[ty_float, hi, v2, 1]);
        (lo, hi)
    };
    let (r2, r3) = {
        let v2 = b.alloc_id();
        push_op(
            &mut b.body,
            OP_EXT_INST,
            &[ty_v2f, v2, b.glsl_ext_id, GLSL_UNPACK_HALF_2X16, p1_u],
        );
        let lo = b.alloc_id();
        let hi = b.alloc_id();
        push_op(&mut b.body, OP_COMPOSITE_EXTRACT, &[ty_float, lo, v2, 0]);
        push_op(&mut b.body, OP_COMPOSITE_EXTRACT, &[ty_float, hi, v2, 1]);
        (lo, hi)
    };
    push_op(&mut b.body, OP_BRANCH, &[lbl_mid_merge]);

    push_op(&mut b.body, OP_LABEL, &[lbl_mid_merge]);
    push_op(
        &mut b.body,
        OP_PHI,
        &[ty_float, m0, u0, lbl_loop_body, r0, lbl_mid_round],
    );
    push_op(
        &mut b.body,
        OP_PHI,
        &[ty_float, m1, u1, lbl_loop_body, r1, lbl_mid_round],
    );
    push_op(
        &mut b.body,
        OP_PHI,
        &[ty_float, m2, u2, lbl_loop_body, r2, lbl_mid_round],
    );
    push_op(
        &mut b.body,
        OP_PHI,
        &[ty_float, m3, u3, lbl_loop_body, r3, lbl_mid_round],
    );
    push_op(&mut b.body, OP_BRANCH, &[lbl_loop_cont]);

    push_op(&mut b.body, OP_LABEL, &[lbl_loop_cont]);
    push_op(&mut b.body, OP_IADD, &[ty_u32, pair_next, pair, c1]);
    push_op(&mut b.body, OP_BRANCH, &[lbl_loop_hdr]);

    // Loop exit: return FP32 accumulators directly or pack to two FP16x2 words.
    push_op(&mut b.body, OP_LABEL, &[lbl_loop_merge]);
    push_op(&mut b.body, OP_SELECTION_MERGE, &[lbl_ret_merge, 0]);
    push_op(
        &mut b.body,
        OP_BRANCH_CONDITIONAL,
        &[is_dst_f32, lbl_ret_merge, lbl_pack_dst],
    );

    push_op(&mut b.body, OP_LABEL, &[lbl_pack_dst]);
    let d0_u = emit_pack_half_pair_ids(b, acc0, acc1);
    let d1_u = emit_pack_half_pair_ids(b, acc2, acc3);
    let d0_f = b.alloc_id();
    let d1_f = b.alloc_id();
    push_op(&mut b.body, OP_BITCAST, &[ty_float, d0_f, d0_u]);
    push_op(&mut b.body, OP_BITCAST, &[ty_float, d1_f, d1_u]);
    push_op(&mut b.body, OP_BRANCH, &[lbl_ret_merge]);

    push_op(&mut b.body, OP_LABEL, &[lbl_ret_merge]);
    let out0 = b.alloc_id();
    let out1 = b.alloc_id();
    let out2 = b.alloc_id();
    let out3 = b.alloc_id();
    push_op(
        &mut b.body,
        OP_PHI,
        &[ty_float, out0, acc0, lbl_loop_merge, d0_f, lbl_pack_dst],
    );
    push_op(
        &mut b.body,
        OP_PHI,
        &[ty_float, out1, acc1, lbl_loop_merge, d1_f, lbl_pack_dst],
    );
    push_op(
        &mut b.body,
        OP_PHI,
        &[ty_float, out2, acc2, lbl_loop_merge, zero_f, lbl_pack_dst],
    );
    push_op(
        &mut b.body,
        OP_PHI,
        &[ty_float, out3, acc3, lbl_loop_merge, zero_f, lbl_pack_dst],
    );
    let res_vec = b.alloc_id();
    push_op(
        &mut b.body,
        OP_COMPOSITE_CONSTRUCT,
        &[ty_v4f, res_vec, out0, out1, out2, out3],
    );
    push_op(&mut b.body, OP_RETURN_VALUE, &[res_vec]);
    push_op(&mut b.body, OP_FUNCTION_END, &[]);
    Ok(fn_id)
}

#[expect(
    clippy::too_many_arguments,
    reason = "maps TensorMulAdd168 operands directly onto the shared SPIR-V helper call"
)]
fn emit_tensor_mul_add_168(
    b: &mut SpirvBuilder<'_>,
    a: [ValueId; 4],
    b_src: [ValueId; 2],
    c: [ValueId; 4],
    depth: u8,
    src_c_f32: bool,
    dst_f32: bool,
    val_map: &BTreeMap<ValueId, u32>,
) -> Result<u32, ShaderError> {
    let fn_id = b.hmma_168_fn_id.ok_or(ShaderError::InvalidSpirv {
        word_offset: 0,
        reason: "TensorMulAdd168 helper function not declared",
    })?;
    let a0 = lookup_val(a[0], val_map)?;
    let a1 = lookup_val(a[1], val_map)?;
    let a2 = lookup_val(a[2], val_map)?;
    let a3 = lookup_val(a[3], val_map)?;
    let b0 = lookup_val(b_src[0], val_map)?;
    let b1 = lookup_val(b_src[1], val_map)?;
    let c0 = lookup_val(c[0], val_map)?;
    let c1 = lookup_val(c[1], val_map)?;
    let c2 = lookup_val(c[2], val_map)?;
    let c3 = lookup_val(c[3], val_map)?;
    let f16_acc = !dst_f32 && !src_c_f32;
    let flags = u32::from(depth >= 16)
        | (u32::from(src_c_f32) << 1)
        | (u32::from(dst_f32) << 2)
        | (u32::from(f16_acc) << 3);
    let flags_id = b.const_u32(flags);
    let res = b.alloc_id();
    push_op(
        &mut b.body,
        OP_FUNCTION_CALL,
        &[
            b.ty_vec4_f32,
            res,
            fn_id,
            a0,
            a1,
            a2,
            a3,
            b0,
            b1,
            c0,
            c1,
            c2,
            c3,
            flags_id,
        ],
    );
    Ok(res)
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
