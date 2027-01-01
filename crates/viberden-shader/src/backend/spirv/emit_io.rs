//! SPIR-V 1.3 I/O, epilogue, terminator, dynamic cbuf, sysval, texture, and UNORM24 depth emission.

use std::collections::BTreeMap;

use crate::backend::spirv::emit::{SpirvBuilder, VarKey};
use crate::backend::spirv::emit_alu::lookup_val;
use crate::backend::spirv::ops::{
    DEC_NO_CONTRACTION, GLSL_FMAX, GLSL_FMIN, GLSL_ROUND_EVEN, GLSL_UMIN, IMAGE_OPERAND_BIAS,
    IMAGE_OPERAND_CONST_OFFSET, IMAGE_OPERAND_CONST_OFFSETS, IMAGE_OPERAND_GRAD, IMAGE_OPERAND_LOD,
    IMAGE_OPERAND_OFFSET, OP_ACCESS_CHAIN, OP_BITCAST, OP_BITWISE_AND, OP_BITWISE_OR, OP_BRANCH,
    OP_BRANCH_CONDITIONAL, OP_COMPOSITE_CONSTRUCT, OP_COMPOSITE_EXTRACT, OP_CONVERT_F_TO_U,
    OP_CONVERT_S_TO_F, OP_CONVERT_U_TO_F, OP_DECORATE, OP_DEMOTE_TO_HELPER_INVOCATION, OP_EXT_INST,
    OP_FADD, OP_FDIV, OP_FMUL, OP_FNEGATE, OP_FORD_EQUAL, OP_FORD_GREATER_THAN,
    OP_FORD_GREATER_THAN_EQUAL, OP_FORD_LESS_THAN, OP_FORD_LESS_THAN_EQUAL, OP_FORD_NOT_EQUAL,
    OP_IADD, OP_IEQUAL, OP_IMAGE, OP_IMAGE_DREF_GATHER, OP_IMAGE_FETCH, OP_IMAGE_GATHER,
    OP_IMAGE_QUERY_LEVELS, OP_IMAGE_QUERY_LOD, OP_IMAGE_QUERY_SIZE, OP_IMAGE_QUERY_SIZE_LOD,
    OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD, OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD,
    OP_IMAGE_SAMPLE_EXPLICIT_LOD, OP_IMAGE_SAMPLE_IMPLICIT_LOD, OP_IMUL,
    OP_IS_HELPER_INVOCATION_EXT, OP_ISUB, OP_KILL, OP_LABEL, OP_LOAD, OP_LOGICAL_AND,
    OP_LOGICAL_NOT, OP_LOOP_MERGE, OP_RETURN, OP_SELECT, OP_SELECTION_MERGE, OP_SHIFT_LEFT_LOGICAL,
    OP_SHIFT_RIGHT_LOGICAL, OP_STORE, OP_SWITCH, OP_UGREATER_THAN, OP_UGREATER_THAN_EQUAL,
    OP_ULESS_THAN, OP_UNREACHABLE, push_op,
};
use crate::backend::spirv::types::{SpvCapabilities, SpvTypeKey};
use crate::contract::{AlphaTestFunc, ColorOutputType, ShaderError, ShaderStage};
use crate::ir::{AttrId, BlockId, Inst, IrProgram, SysVal, TexLodMode, TexTarget, ValueId};

pub(super) fn input_var_key(stage: ShaderStage, attr: AttrId) -> Option<(VarKey, u32)> {
    match (stage, attr) {
        (
            ShaderStage::Fragment
            | ShaderStage::Geometry
            | ShaderStage::TessControl
            | ShaderStage::TessEval,
            AttrId::Position(c),
        ) if c < 4 => Some((VarKey::InputPosition, u32::from(c))),
        (
            ShaderStage::Geometry | ShaderStage::TessControl | ShaderStage::TessEval,
            AttrId::PointSize,
        ) => Some((VarKey::InputPointSize, 0)),
        (ShaderStage::Fragment, AttrId::PointCoord(c)) if c < 2 => {
            Some((VarKey::InputPointCoord, u32::from(c)))
        }
        (
            ShaderStage::Fragment
            | ShaderStage::Geometry
            | ShaderStage::TessControl
            | ShaderStage::TessEval,
            AttrId::ClipDistance(c),
        ) if c < 8 => Some((VarKey::InputClipDistance, u32::from(c))),
        (ShaderStage::Fragment, AttrId::Layer) => Some((VarKey::InputLayer, 0)),
        (ShaderStage::Fragment, AttrId::ViewportIndex) => Some((VarKey::InputViewportIndex, 0)),
        (
            ShaderStage::Fragment
            | ShaderStage::Geometry
            | ShaderStage::TessControl
            | ShaderStage::TessEval,
            AttrId::PrimitiveId,
        ) => Some((VarKey::InputPrimitiveId, 0)),
        (ShaderStage::TessEval, AttrId::TessCoord(c)) if c < 3 => {
            Some((VarKey::InputTessCoord, u32::from(c)))
        }
        (ShaderStage::TessEval, AttrId::TessLevelOuter(c)) if c < 4 => {
            Some((VarKey::InputTessLevelOuter, u32::from(c)))
        }
        (ShaderStage::TessEval, AttrId::TessLevelInner(c)) if c < 2 => {
            Some((VarKey::InputTessLevelInner, u32::from(c)))
        }
        (ShaderStage::TessEval, AttrId::PatchGeneric(loc, c)) if c < 4 => {
            Some((VarKey::InputPatchGeneric(loc), u32::from(c)))
        }
        (
            ShaderStage::Vertex
            | ShaderStage::Geometry
            | ShaderStage::Fragment
            | ShaderStage::TessControl
            | ShaderStage::TessEval,
            AttrId::Generic(loc, c),
        ) if c < 4 => Some((VarKey::InputGeneric(loc), u32::from(c))),
        _ => None,
    }
}

pub(super) fn output_var_key(stage: ShaderStage, attr: AttrId) -> Option<(VarKey, u32)> {
    match (stage, attr) {
        (
            ShaderStage::Vertex
            | ShaderStage::Geometry
            | ShaderStage::TessControl
            | ShaderStage::TessEval,
            AttrId::Position(c),
        ) if c < 4 => Some((VarKey::OutputPosition, u32::from(c))),
        (
            ShaderStage::Vertex
            | ShaderStage::Geometry
            | ShaderStage::TessControl
            | ShaderStage::TessEval,
            AttrId::PointSize,
        ) => Some((VarKey::OutputPointSize, 0)),
        (
            ShaderStage::Vertex
            | ShaderStage::Geometry
            | ShaderStage::TessControl
            | ShaderStage::TessEval,
            AttrId::ClipDistance(c),
        ) if c < 8 => Some((VarKey::OutputClipDistance, u32::from(c))),
        (ShaderStage::Vertex | ShaderStage::Geometry | ShaderStage::TessEval, AttrId::Layer) => {
            Some((VarKey::OutputLayer, 0))
        }
        (
            ShaderStage::Vertex | ShaderStage::Geometry | ShaderStage::TessEval,
            AttrId::ViewportIndex,
        ) => Some((VarKey::OutputViewportIndex, 0)),
        (ShaderStage::Geometry, AttrId::PrimitiveId) => Some((VarKey::OutputPrimitiveId, 0)),
        (ShaderStage::TessControl, AttrId::TessLevelOuter(c)) if c < 4 => {
            Some((VarKey::OutputTessLevelOuter, u32::from(c)))
        }
        (ShaderStage::TessControl, AttrId::TessLevelInner(c)) if c < 2 => {
            Some((VarKey::OutputTessLevelInner, u32::from(c)))
        }
        (ShaderStage::TessControl, AttrId::PatchGeneric(loc, c)) if c < 4 => {
            Some((VarKey::OutputPatchGeneric(loc), u32::from(c)))
        }
        (
            ShaderStage::Vertex
            | ShaderStage::Geometry
            | ShaderStage::TessControl
            | ShaderStage::TessEval,
            AttrId::Generic(loc, c),
        ) if c < 4 => Some((VarKey::OutputGeneric(loc), u32::from(c))),
        (ShaderStage::Fragment, AttrId::ColorTarget(rt, c)) if c < 4 => {
            Some((VarKey::OutputColor(rt), u32::from(c)))
        }
        (ShaderStage::Fragment, AttrId::FragDepth) => Some((VarKey::OutputFragDepth, 0)),
        (ShaderStage::Fragment, AttrId::SampleMask) => Some((VarKey::OutputSampleMask, 0)),
        _ => None,
    }
}

/// Applies the viewport swizzle and the OpenGL depth range to the components of a position.
pub(super) fn swizzled_clip_position(
    b: &mut SpirvBuilder<'_>,
    position: [u32; 4],
) -> Result<[u32; 4], ShaderError> {
    let mut comps = position;
    if !b.config.viewport_swizzle.is_identity() {
        for (dst, lane) in comps.iter_mut().zip(b.config.viewport_swizzle.lanes()) {
            let source =
                position
                    .get(usize::from(lane >> 1))
                    .copied()
                    .ok_or(ShaderError::InvalidSpirv {
                        word_offset: 0,
                        reason: "viewport swizzle lane out of range (must be < 8)",
                    })?;
            *dst = if (lane & 1) != 0 {
                let neg = b.alloc_id();
                push_op(&mut b.body, OP_FNEGATE, &[b.ty_f32, neg, source]);
                neg
            } else {
                source
            };
        }
    }
    if b.config.convert_depth_mode_minus_one_to_one {
        let half = b.const_f32(0.5_f32.to_bits());
        let sum = b.alloc_id();
        let scaled = b.alloc_id();
        push_op(&mut b.body, OP_FADD, &[b.ty_f32, sum, comps[2], comps[3]]);
        push_op(&mut b.body, OP_FMUL, &[b.ty_f32, scaled, sum, half]);
        comps[2] = scaled;
    }
    Ok(comps)
}

/// Gives the position the viewport swizzle and the depth range of the host. Runs once for each vertex
/// that leaves the last stage before the rasterizer: on return, or on every emit of a Geometry shader.
pub(super) fn emit_clip_position_epilogue(b: &mut SpirvBuilder<'_>) -> Result<(), ShaderError> {
    let Some(&pos_var) = b.io_vars.get(&VarKey::OutputPosition) else {
        return Ok(());
    };
    if b.config.viewport_swizzle.is_identity() && !b.config.convert_depth_mode_minus_one_to_one {
        return Ok(());
    }
    let loaded = b.alloc_id();
    push_op(&mut b.body, OP_LOAD, &[b.ty_vec4_f32, loaded, pos_var]);
    let mut comps = [0u32; 4];
    for (index, dst) in (0u32..).zip(comps.iter_mut()) {
        *dst = b.alloc_id();
        push_op(
            &mut b.body,
            OP_COMPOSITE_EXTRACT,
            &[b.ty_f32, *dst, loaded, index],
        );
    }
    let swizzled = swizzled_clip_position(b, comps)?;
    let position = b.alloc_id();
    let mut operands = vec![b.ty_vec4_f32, position];
    operands.extend(swizzled);
    push_op(&mut b.body, OP_COMPOSITE_CONSTRUCT, &operands);
    push_op(&mut b.body, OP_STORE, &[pos_var, position]);
    Ok(())
}

/// Discards the samples of a pixel that the alpha of color 0 leaves out: of `n` samples, sample `i`
/// stays while alpha is at least `(i + 0.5) / n`, so the part that stays rounds to alpha.
fn emit_alpha_to_coverage(b: &mut SpirvBuilder<'_>) -> Result<(), ShaderError> {
    let [across, down] = b.config.sample_grid;
    if !b.config.alpha_to_coverage
        || (across <= 1 && down <= 1)
        || b.config.color_output_types[0] != ColorOutputType::Float
    {
        return Ok(());
    }
    let Some(&color0_var) = b.io_vars.get(&VarKey::OutputColor(0)) else {
        return Ok(());
    };
    let coord_var = b.declare_io_var(VarKey::InputPosition)?;
    let coord = b.alloc_id();
    push_op(&mut b.body, OP_LOAD, &[b.ty_vec4_f32, coord, coord_var]);
    let place = |b: &mut SpirvBuilder<'_>, axis: u32, count: u8| {
        // Every sample grid is a power of two across and down.
        let last = b.const_u32(u32::from(count).saturating_sub(1));
        let [value, whole, rest] = [b.alloc_id(), b.alloc_id(), b.alloc_id()];
        push_op(
            &mut b.body,
            OP_COMPOSITE_EXTRACT,
            &[b.ty_f32, value, coord, axis],
        );
        push_op(&mut b.body, OP_CONVERT_F_TO_U, &[b.ty_u32, whole, value]);
        push_op(&mut b.body, OP_BITWISE_AND, &[b.ty_u32, rest, whole, last]);
        rest
    };
    let column = place(b, 0, across);
    let row = place(b, 1, down);
    let across_id = b.const_u32(u32::from(across));
    let [before, index, index_f32, scaled, least] = [
        b.alloc_id(),
        b.alloc_id(),
        b.alloc_id(),
        b.alloc_id(),
        b.alloc_id(),
    ];
    push_op(&mut b.body, OP_IMUL, &[b.ty_u32, before, row, across_id]);
    push_op(&mut b.body, OP_IADD, &[b.ty_u32, index, before, column]);
    push_op(
        &mut b.body,
        OP_CONVERT_U_TO_F,
        &[b.ty_f32, index_f32, index],
    );
    let part = (f32::from(across) * f32::from(down)).recip();
    let part_id = b.const_f32(part.to_bits());
    let half_id = b.const_f32((part * 0.5).to_bits());
    push_op(
        &mut b.body,
        OP_FMUL,
        &[b.ty_f32, scaled, index_f32, part_id],
    );
    push_op(&mut b.body, OP_FADD, &[b.ty_f32, least, scaled, half_id]);
    let [color, alpha, kept] = [b.alloc_id(), b.alloc_id(), b.alloc_id()];
    push_op(&mut b.body, OP_LOAD, &[b.ty_vec4_f32, color, color0_var]);
    push_op(
        &mut b.body,
        OP_COMPOSITE_EXTRACT,
        &[b.ty_f32, alpha, color, 3],
    );
    push_op(
        &mut b.body,
        OP_FORD_GREATER_THAN_EQUAL,
        &[b.ty_bool, kept, alpha, least],
    );
    emit_kill_unless(b, kept);
    Ok(())
}

fn emit_kill_unless(b: &mut SpirvBuilder<'_>, pass: u32) {
    let keep_lbl = b.alloc_id();
    let kill_lbl = b.alloc_id();
    push_op(&mut b.body, OP_SELECTION_MERGE, &[keep_lbl, 0]);
    push_op(
        &mut b.body,
        OP_BRANCH_CONDITIONAL,
        &[pass, keep_lbl, kill_lbl],
    );
    push_op(&mut b.body, OP_LABEL, &[kill_lbl]);
    push_op(&mut b.body, OP_KILL, &[]);
    push_op(&mut b.body, OP_LABEL, &[keep_lbl]);
}

fn emit_return_epilogue(b: &mut SpirvBuilder<'_>) -> Result<bool, ShaderError> {
    if matches!(b.stage, ShaderStage::Vertex | ShaderStage::TessEval) {
        emit_clip_position_epilogue(b)?;
        return Ok(false);
    }
    if b.stage != ShaderStage::Fragment {
        return Ok(false);
    }
    emit_alpha_to_coverage(b)?;
    let Some(at) = b
        .config
        .alpha_test
        .filter(|a| a.func != AlphaTestFunc::Always)
    else {
        return Ok(false);
    };
    // `Never` always discards regardless of RT0 format or presence.
    if at.func == AlphaTestFunc::Never {
        push_op(&mut b.body, OP_KILL, &[]);
        return Ok(true);
    }
    if b.config.color_output_types[0] != ColorOutputType::Float {
        return Err(ShaderError::UnsupportedFeature {
            offset: 0,
            detail: "alpha_test_non_float_rt0",
        });
    }
    let Some(&color0_var) = b.io_vars.get(&VarKey::OutputColor(0)) else {
        return Err(ShaderError::UnsupportedFeature {
            offset: 0,
            detail: "alpha_test_missing_rt0",
        });
    };
    // NaN `ref` always fails ordered comparisons (including `OpFOrdNotEqual`); emit
    // unconditional `OpKill` without materializing NaN.
    if f32::from_bits(at.ref_bits).is_nan() {
        push_op(&mut b.body, OP_KILL, &[]);
        return Ok(true);
    }
    let cmp_op = match at.func {
        AlphaTestFunc::Less => OP_FORD_LESS_THAN,
        AlphaTestFunc::Equal => OP_FORD_EQUAL,
        AlphaTestFunc::LessOrEqual => OP_FORD_LESS_THAN_EQUAL,
        AlphaTestFunc::Greater => OP_FORD_GREATER_THAN,
        AlphaTestFunc::NotEqual => OP_FORD_NOT_EQUAL,
        AlphaTestFunc::GreaterOrEqual => OP_FORD_GREATER_THAN_EQUAL,
        AlphaTestFunc::Never | AlphaTestFunc::Always => return Ok(false),
    };
    let color_val = b.alloc_id();
    let alpha_val = b.alloc_id();
    let alpha_bits = b.alloc_id();
    let abs_mask = b.const_u32(F32_ABS_MASK);
    let abs_bits = b.alloc_id();
    let inf_bits = b.const_u32(F32_INF_EXP_BITS);
    let is_nan = b.alloc_id();
    let zero_f32 = b.const_f32(0.0_f32.to_bits());
    let safe_alpha = b.alloc_id();
    let ord_pass = b.alloc_id();
    let not_nan = b.alloc_id();
    let pass = b.alloc_id();
    let ref_id = b.const_f32(at.ref_bits);
    push_op(
        &mut b.body,
        OP_LOAD,
        &[b.ty_vec4_f32, color_val, color0_var],
    );
    push_op(
        &mut b.body,
        OP_COMPOSITE_EXTRACT,
        &[b.ty_f32, alpha_val, color_val, 3],
    );
    // IEEE-754 bitwise NaN guard keeps `OpFOrd*` immune to backend `nnan` fast-math (AMD LLPC):
    // NaN never enters the FP compare and always evaluates to discard.
    push_op(&mut b.body, OP_BITCAST, &[b.ty_u32, alpha_bits, alpha_val]);
    push_op(
        &mut b.body,
        OP_BITWISE_AND,
        &[b.ty_u32, abs_bits, alpha_bits, abs_mask],
    );
    push_op(
        &mut b.body,
        OP_UGREATER_THAN,
        &[b.ty_bool, is_nan, abs_bits, inf_bits],
    );
    push_op(
        &mut b.body,
        OP_SELECT,
        &[b.ty_f32, safe_alpha, is_nan, zero_f32, alpha_val],
    );
    push_op(
        &mut b.body,
        cmp_op,
        &[b.ty_bool, ord_pass, safe_alpha, ref_id],
    );
    push_op(&mut b.body, OP_LOGICAL_NOT, &[b.ty_bool, not_nan, is_nan]);
    push_op(
        &mut b.body,
        OP_LOGICAL_AND,
        &[b.ty_bool, pass, not_nan, ord_pass],
    );
    emit_kill_unless(b, pass);
    Ok(false)
}

pub(super) fn emit_terminator_inst(
    b: &mut SpirvBuilder<'_>,
    inst: &Inst,
    block_labels: &BTreeMap<BlockId, u32>,
    val_map: &BTreeMap<ValueId, u32>,
) -> Result<bool, ShaderError> {
    match *inst {
        Inst::Discard => {
            if b.config.demote_to_helper_invocation {
                b.capabilities
                    .enable(SpvCapabilities::DEMOTE_TO_HELPER_INVOCATION);
                push_op(&mut b.body, OP_DEMOTE_TO_HELPER_INVOCATION, &[]);
            } else {
                push_op(&mut b.body, OP_KILL, &[]);
            }
        }
        Inst::Return => {
            if !emit_return_epilogue(b)? {
                push_op(&mut b.body, OP_RETURN, &[]);
            }
        }
        Inst::Unreachable => {
            push_op(&mut b.body, OP_UNREACHABLE, &[]);
        }
        Inst::Branch(target) => {
            let lbl = block_labels
                .get(&target)
                .copied()
                .ok_or(ShaderError::InvalidSpirv {
                    word_offset: 0,
                    reason: "missing branch target label",
                })?;
            push_op(&mut b.body, OP_BRANCH, &[lbl]);
        }
        Inst::CondBranch {
            cond,
            true_block,
            false_block,
            merge_block,
        } => {
            let lc = lookup_val(cond, val_map)?;
            let tl = block_labels
                .get(&true_block)
                .copied()
                .ok_or(ShaderError::InvalidSpirv {
                    word_offset: 0,
                    reason: "missing true branch label",
                })?;
            let fl = block_labels
                .get(&false_block)
                .copied()
                .ok_or(ShaderError::InvalidSpirv {
                    word_offset: 0,
                    reason: "missing false branch label",
                })?;
            let ml = block_labels
                .get(&merge_block)
                .copied()
                .ok_or(ShaderError::InvalidSpirv {
                    word_offset: 0,
                    reason: "missing merge block label",
                })?;
            push_op(&mut b.body, OP_SELECTION_MERGE, &[ml, 0]);
            push_op(&mut b.body, OP_BRANCH_CONDITIONAL, &[lc, tl, fl]);
        }
        Inst::LoopCondBranch {
            cond,
            body_block,
            merge_block,
            continue_block,
        } => {
            let lc = lookup_val(cond, val_map)?;
            let bl = block_labels
                .get(&body_block)
                .copied()
                .ok_or(ShaderError::InvalidSpirv {
                    word_offset: 0,
                    reason: "missing loop body label",
                })?;
            let ml = block_labels
                .get(&merge_block)
                .copied()
                .ok_or(ShaderError::InvalidSpirv {
                    word_offset: 0,
                    reason: "missing loop merge label",
                })?;
            let cl =
                block_labels
                    .get(&continue_block)
                    .copied()
                    .ok_or(ShaderError::InvalidSpirv {
                        word_offset: 0,
                        reason: "missing loop continue label",
                    })?;
            push_op(&mut b.body, OP_LOOP_MERGE, &[ml, cl, 0]);
            push_op(&mut b.body, OP_BRANCH_CONDITIONAL, &[lc, bl, ml]);
        }
        Inst::LoopBranch {
            body_block,
            merge_block,
            continue_block,
        } => {
            let bl = block_labels
                .get(&body_block)
                .copied()
                .ok_or(ShaderError::InvalidSpirv {
                    word_offset: 0,
                    reason: "missing loop body label",
                })?;
            let ml = block_labels
                .get(&merge_block)
                .copied()
                .ok_or(ShaderError::InvalidSpirv {
                    word_offset: 0,
                    reason: "missing loop merge label",
                })?;
            let cl =
                block_labels
                    .get(&continue_block)
                    .copied()
                    .ok_or(ShaderError::InvalidSpirv {
                        word_offset: 0,
                        reason: "missing loop continue label",
                    })?;
            push_op(&mut b.body, OP_LOOP_MERGE, &[ml, cl, 0]);
            push_op(&mut b.body, OP_BRANCH, &[bl]);
        }
        _ => return emit_switch_terminator(b, inst, block_labels, val_map),
    }
    Ok(true)
}

pub(super) fn emit_switch_terminator(
    b: &mut SpirvBuilder<'_>,
    inst: &Inst,
    block_labels: &BTreeMap<BlockId, u32>,
    val_map: &BTreeMap<ValueId, u32>,
) -> Result<bool, ShaderError> {
    let Inst::Switch {
        selector,
        default_block,
        merge_block,
        targets,
    } = inst
    else {
        return Ok(false);
    };
    let sel = lookup_val(*selector, val_map)?;
    let dl = block_labels
        .get(default_block)
        .copied()
        .ok_or(ShaderError::InvalidSpirv {
            word_offset: 0,
            reason: "missing switch default label",
        })?;
    let ml = block_labels
        .get(merge_block)
        .copied()
        .ok_or(ShaderError::InvalidSpirv {
            word_offset: 0,
            reason: "missing switch merge label",
        })?;
    let mut ops = Vec::with_capacity(targets.len().saturating_mul(2).saturating_add(2));
    ops.push(sel);
    ops.push(dl);
    for &(lit, tgt) in targets {
        let tl = block_labels
            .get(&tgt)
            .copied()
            .ok_or(ShaderError::InvalidSpirv {
                word_offset: 0,
                reason: "missing switch target label",
            })?;
        ops.push(lit);
        ops.push(tl);
    }
    push_op(&mut b.body, OP_SELECTION_MERGE, &[ml, 0]);
    push_op(&mut b.body, OP_SWITCH, &ops);
    Ok(true)
}

pub(super) fn emit_load_cbuf_dynamic(
    b: &mut SpirvBuilder,
    binding: u32,
    byte_offset: ValueId,
    val_map: &BTreeMap<ValueId, u32>,
) -> Result<u32, ShaderError> {
    let (var_id, vec4_count, ptr_u32_ty) =
        b.cbuf_vars
            .get(&binding)
            .copied()
            .ok_or(ShaderError::InvalidSpirv {
                word_offset: 0,
                reason: "undeclared cbuf binding (run collect_resources first)",
            })?;
    let off_id = lookup_val(byte_offset, val_map)?;
    let zero_id = b.const_u32(0);
    let c2 = b.const_u32(2);
    let c3 = b.const_u32(3);
    let c4 = b.const_u32(4);
    let count_id = b.const_u32(vec4_count);
    let max_vec_id = b.const_u32(vec4_count.saturating_sub(1));
    let raw_vec_idx = b.alloc_id();
    let in_bounds = b.alloc_id();
    let vec_idx = b.alloc_id();
    let word_idx = b.alloc_id();
    let comp_idx = b.alloc_id();
    let ptr_id = b.alloc_id();
    let loaded_id = b.alloc_id();
    let res_id = b.alloc_id();
    push_op(
        &mut b.body,
        OP_SHIFT_RIGHT_LOGICAL,
        &[b.ty_u32, raw_vec_idx, off_id, c4],
    );
    push_op(
        &mut b.body,
        OP_ULESS_THAN,
        &[b.ty_bool, in_bounds, raw_vec_idx, count_id],
    );
    push_op(
        &mut b.body,
        OP_EXT_INST,
        &[
            b.ty_u32,
            vec_idx,
            b.glsl_ext_id,
            GLSL_UMIN,
            raw_vec_idx,
            max_vec_id,
        ],
    );
    push_op(
        &mut b.body,
        OP_SHIFT_RIGHT_LOGICAL,
        &[b.ty_u32, word_idx, off_id, c2],
    );
    push_op(
        &mut b.body,
        OP_BITWISE_AND,
        &[b.ty_u32, comp_idx, word_idx, c3],
    );
    push_op(
        &mut b.body,
        OP_ACCESS_CHAIN,
        &[
            ptr_u32_ty,
            ptr_id,
            var_id,
            zero_id,
            vec_idx,
            comp_idx,
        ],
    );
    push_op(&mut b.body, OP_LOAD, &[b.ty_u32, loaded_id, ptr_id]);
    push_op(
        &mut b.body,
        OP_SELECT,
        &[b.ty_u32, res_id, in_bounds, loaded_id, zero_id],
    );
    Ok(res_id)
}

pub(super) fn emit_extract_u32_partition(
    b: &mut SpirvBuilder,
    vec4_u32: u32,
) -> Result<u32, ShaderError> {
    if b.device_caps.subgroup_size <= 32 {
        let out = b.alloc_id();
        push_op(
            &mut b.body,
            OP_COMPOSITE_EXTRACT,
            &[b.ty_u32, out, vec4_u32, 0],
        );
        return Ok(out);
    }
    let lane_var = b.declare_io_var(VarKey::InputSubgroupLocalInvocationId)?;
    let raw_lane = b.alloc_id();
    push_op(&mut b.body, OP_LOAD, &[b.ty_u32, raw_lane, lane_var]);
    let c5 = b.const_u32(5);
    let part = b.alloc_id();
    push_op(
        &mut b.body,
        OP_SHIFT_RIGHT_LOGICAL,
        &[b.ty_u32, part, raw_lane, c5],
    );
    let mut acc = b.const_u32(0);
    for lane in 0u32..4u32 {
        let elem = b.alloc_id();
        push_op(
            &mut b.body,
            OP_COMPOSITE_EXTRACT,
            &[b.ty_u32, elem, vec4_u32, lane],
        );
        let c_lane = b.const_u32(lane);
        let eq = b.alloc_id();
        push_op(&mut b.body, OP_IEQUAL, &[b.ty_bool, eq, part, c_lane]);
        let next = b.alloc_id();
        push_op(&mut b.body, OP_SELECT, &[b.ty_u32, next, eq, elem, acc]);
        acc = next;
    }
    Ok(acc)
}

fn emit_vertex_instance_sysval(b: &mut SpirvBuilder, sv: SysVal) -> Result<u32, ShaderError> {
    if b.stage != ShaderStage::Vertex {
        return Err(ShaderError::InvalidSpirv {
            word_offset: 0,
            reason: "VertexIndex/InstanceIndex only valid in vertex stage",
        });
    }
    if sv == SysVal::VertexIndex {
        let var_id = b.declare_io_var(VarKey::InputVertexIndex)?;
        let id = b.alloc_id();
        push_op(&mut b.body, OP_LOAD, &[b.ty_u32, id, var_id]);
        return Ok(id);
    }
    // Maxwell/Ampere ALD 0x2F8 (`SR_INSTANCE_ID` / GL `gl_InstanceID`) excludes the base instance
    // (the guest adds it from CB0) but keeps counting across `Subsequent` draws. Vulkan
    // `InstanceIndex` includes `firstInstance`, which holds both, so drop it and add the count back.
    let idx_var = b.declare_io_var(VarKey::InputInstanceIndex)?;
    let base_var = b.declare_io_var(VarKey::InputBaseInstance)?;
    let idx_id = b.alloc_id();
    let base_id = b.alloc_id();
    let local_id = b.alloc_id();
    push_op(&mut b.body, OP_LOAD, &[b.ty_u32, idx_id, idx_var]);
    push_op(&mut b.body, OP_LOAD, &[b.ty_u32, base_id, base_var]);
    push_op(&mut b.body, OP_ISUB, &[b.ty_u32, local_id, idx_id, base_id]);
    let offset_ptr = b.draw_instance_offset_ptr();
    let offset_id = b.alloc_id();
    push_op(&mut b.body, OP_LOAD, &[b.ty_u32, offset_id, offset_ptr]);
    let id = b.alloc_id();
    push_op(&mut b.body, OP_IADD, &[b.ty_u32, id, local_id, offset_id]);
    Ok(id)
}

fn emit_quad_lane(b: &mut SpirvBuilder) -> Result<u32, ShaderError> {
    if b.stage != ShaderStage::Fragment {
        return Err(ShaderError::InvalidSpirv {
            word_offset: 0,
            reason: "QuadLane only valid in fragment stage",
        });
    }
    let var_id = b.declare_io_var(VarKey::InputPosition)?;
    let coord = b.alloc_id();
    push_op(&mut b.body, OP_LOAD, &[b.ty_vec4_f32, coord, var_id]);
    let one = b.const_u32(1);
    let [column, row] = [0, 1].map(|axis| {
        let [value, whole] = [b.alloc_id(), b.alloc_id()];
        push_op(
            &mut b.body,
            OP_COMPOSITE_EXTRACT,
            &[b.ty_f32, value, coord, axis],
        );
        push_op(&mut b.body, OP_CONVERT_F_TO_U, &[b.ty_u32, whole, value]);
        b.emit_u32_op(OP_BITWISE_AND, whole, one)
    });
    let row_bit = b.emit_u32_op(OP_SHIFT_LEFT_LOGICAL, row, one);
    Ok(b.emit_u32_op(OP_BITWISE_OR, column, row_bit))
}

pub(super) fn emit_sysval_inst(b: &mut SpirvBuilder, sv: SysVal) -> Result<u32, ShaderError> {
    let res_id = match sv {
        SysVal::VertexIndex | SysVal::InstanceIndex => emit_vertex_instance_sysval(b, sv)?,
        SysVal::InvocationId => {
            if !matches!(b.stage, ShaderStage::TessControl | ShaderStage::Geometry) {
                return Err(ShaderError::InvalidSpirv {
                    word_offset: 0,
                    reason: "InvocationId only valid in tessellation control or geometry stage",
                });
            }
            let var_id = b.declare_io_var(VarKey::InputInvocationId)?;
            let id = b.alloc_id();
            push_op(&mut b.body, OP_LOAD, &[b.ty_u32, id, var_id]);
            id
        }
        SysVal::SubgroupLocalInvocationId => {
            let var_id = b.declare_io_var(VarKey::InputSubgroupLocalInvocationId)?;
            let id = b.alloc_id();
            push_op(&mut b.body, OP_LOAD, &[b.ty_u32, id, var_id]);
            id
        }
        SysVal::QuadLane => emit_quad_lane(b)?,
        SysVal::SubgroupEqMask
        | SysVal::SubgroupLtMask
        | SysVal::SubgroupLeMask
        | SysVal::SubgroupGtMask
        | SysVal::SubgroupGeMask => {
            let key = match sv {
                SysVal::SubgroupEqMask => VarKey::InputSubgroupEqMask,
                SysVal::SubgroupLtMask => VarKey::InputSubgroupLtMask,
                SysVal::SubgroupLeMask => VarKey::InputSubgroupLeMask,
                SysVal::SubgroupGtMask => VarKey::InputSubgroupGtMask,
                _ => VarKey::InputSubgroupGeMask,
            };
            let var_id = b.declare_io_var(key)?;
            let mask_vec = b.alloc_id();
            push_op(&mut b.body, OP_LOAD, &[b.ty_vec4_u32, mask_vec, var_id]);
            emit_extract_u32_partition(b, mask_vec)?
        }
        SysVal::LocalInvocationId(comp) | SysVal::WorkgroupId(comp) => {
            if !matches!(
                b.stage,
                ShaderStage::Compute | ShaderStage::Task | ShaderStage::Mesh
            ) {
                return Err(ShaderError::InvalidSpirv {
                    word_offset: 0,
                    reason: "LocalInvocationId/WorkgroupId only valid in compute, task or mesh stage",
                });
            }
            if comp >= 3 {
                return Err(ShaderError::InvalidSpirv {
                    word_offset: 0,
                    reason: "invalid compute sysval component",
                });
            }
            let key = if matches!(sv, SysVal::LocalInvocationId(_)) {
                VarKey::InputLocalInvocationId
            } else {
                VarKey::InputWorkgroupId
            };
            let var_id = b.declare_io_var(key)?;
            let ptr_ty = b.ty_ptr_in_u32();
            let idx_id = b.const_u32(u32::from(comp));
            let ptr_id = b.alloc_id();
            let id = b.alloc_id();
            push_op(
                &mut b.body,
                OP_ACCESS_CHAIN,
                &[ptr_ty, ptr_id, var_id, idx_id],
            );
            push_op(&mut b.body, OP_LOAD, &[b.ty_u32, id, ptr_id]);
            id
        }
        SysVal::FrontFacing | SysVal::HelperInvocation => {
            if b.stage != ShaderStage::Fragment {
                return Err(ShaderError::InvalidSpirv {
                    word_offset: 0,
                    reason: "FrontFacing/HelperInvocation only valid in fragment stage",
                });
            }
            let bool_id = if sv == SysVal::HelperInvocation && b.config.demote_to_helper_invocation
            {
                b.capabilities
                    .enable(SpvCapabilities::DEMOTE_TO_HELPER_INVOCATION);
                let id = b.alloc_id();
                push_op(&mut b.body, OP_IS_HELPER_INVOCATION_EXT, &[b.ty_bool, id]);
                id
            } else {
                let key = if sv == SysVal::FrontFacing {
                    VarKey::InputFrontFacing
                } else {
                    VarKey::InputHelperInvocation
                };
                let var_id = b.declare_io_var(key)?;
                let id = b.alloc_id();
                push_op(&mut b.body, OP_LOAD, &[b.ty_bool, id, var_id]);
                id
            };
            let true_id = b.const_u32(0xFFFF_FFFF);
            let false_id = b.const_u32(0);
            let id = b.alloc_id();
            push_op(
                &mut b.body,
                OP_SELECT,
                &[b.ty_u32, id, bool_id, true_id, false_id],
            );
            id
        }
        SysVal::SampleId => {
            if b.stage != ShaderStage::Fragment {
                return Err(ShaderError::InvalidSpirv {
                    word_offset: 0,
                    reason: "SampleId only valid in fragment stage",
                });
            }
            let var_id = b.declare_io_var(VarKey::InputSampleId)?;
            let id = b.alloc_id();
            push_op(&mut b.body, OP_LOAD, &[b.ty_u32, id, var_id]);
            id
        }
        SysVal::PatchVertices => {
            if !matches!(b.stage, ShaderStage::TessControl | ShaderStage::TessEval) {
                return Err(ShaderError::InvalidSpirv {
                    word_offset: 0,
                    reason: "PatchVertices only valid in tessellation stages",
                });
            }
            let var_id = b.declare_io_var(VarKey::InputPatchVertices)?;
            let id = b.alloc_id();
            push_op(&mut b.body, OP_LOAD, &[b.ty_u32, id, var_id]);
            id
        }
    };
    Ok(res_id)
}

const CONST_I32_MAX_DEPTH: u8 = 16;

fn try_eval_const_i32(program: &IrProgram, id: ValueId) -> Option<i32> {
    try_eval_const_i32_depth(program, id, CONST_I32_MAX_DEPTH)
}

fn try_eval_const_i32_depth(program: &IrProgram, id: ValueId, depth: u8) -> Option<i32> {
    let next_depth = depth.checked_sub(1)?;
    match program.get_inst(id).map(|n| &n.inst)? {
        Inst::ConstU32(v) => Some(v.cast_signed()),
        Inst::BitcastF32ToU32(v) => match program.get_inst(*v).map(|n| &n.inst)? {
            Inst::ConstF32(bits) => Some(bits.cast_signed()),
            _ => None,
        },
        Inst::Select {
            if_true, if_false, ..
        } => {
            let t = try_eval_const_i32_depth(program, *if_true, next_depth)?;
            let f = try_eval_const_i32_depth(program, *if_false, next_depth)?;
            (t == f).then_some(t)
        }
        Inst::BitFieldExtract {
            base,
            offset,
            count,
            signed,
        } => {
            let b = try_eval_const_i32_depth(program, *base, next_depth)?.cast_unsigned();
            let off = match program.get_inst(*offset).map(|n| &n.inst)? {
                Inst::ConstU32(v) => *v,
                _ => return None,
            };
            let cnt = match program.get_inst(*count).map(|n| &n.inst)? {
                Inst::ConstU32(v) => *v,
                _ => return None,
            };
            if cnt == 0 || cnt > 32 || off >= 32 {
                return None;
            }
            let raw = if cnt == 32 {
                b >> off
            } else {
                (b >> off) & ((1u32 << cnt).saturating_sub(1))
            };
            if *signed {
                let shift = 32u32.saturating_sub(cnt);
                Some((raw.cast_signed() << shift) >> shift)
            } else {
                Some(raw.cast_signed())
            }
        }
        _ => None,
    }
}

fn query_size_components(target: TexTarget) -> u32 {
    match target {
        TexTarget::Color1D => 1,
        TexTarget::ColorArray1D
        | TexTarget::Color2D
        | TexTarget::Color2DMs
        | TexTarget::ColorCube => 2,
        TexTarget::ColorArray2D
        | TexTarget::ColorArray2DMs
        | TexTarget::Color3D
        | TexTarget::ColorArrayCube => 3,
    }
}

fn emit_query_size_vec_from_img(
    b: &mut SpirvBuilder,
    target: TexTarget,
    is_buffer: bool,
    img_id: u32,
    lod_id: u32,
) -> u32 {
    b.capabilities.enable(SpvCapabilities::IMAGE_QUERY);
    let comps = query_size_components(target);
    let res_ty = if comps == 1 {
        b.ty_u32
    } else {
        b.ty_vec_u32(comps)
    };
    let size_id = b.alloc_id();
    if is_buffer {
        push_op(&mut b.body, OP_IMAGE_QUERY_SIZE, &[res_ty, size_id, img_id]);
    } else {
        push_op(
            &mut b.body,
            OP_IMAGE_QUERY_SIZE_LOD,
            &[res_ty, size_id, img_id, lod_id],
        );
    }
    size_id
}

fn emit_query_size_vec(
    b: &mut SpirvBuilder,
    target: TexTarget,
    rank: u32,
    si_id: u32,
    lod_id: u32,
) -> u32 {
    b.capabilities.enable(SpvCapabilities::IMAGE_QUERY);
    let ty_img = b.ty_image_for_rank(target, rank);
    let img_id = b.alloc_id();
    push_op(&mut b.body, OP_IMAGE, &[ty_img, img_id, si_id]);
    emit_query_size_vec_from_img(b, target, false, img_id, lod_id)
}

/// Whether coordinate `i` of `target` is the layer of an array, which comes last.
fn is_layer(target: TexTarget, i: usize) -> bool {
    target.is_arrayed() && i.saturating_add(1) == usize::from(target.coord_components())
}

fn emit_float_coord_vec(
    b: &mut SpirvBuilder,
    target: TexTarget,
    rank: u32,
    si_id: u32,
    coords: [Option<ValueId>; 4],
    dyn_aoffi: Option<[Option<ValueId>; 3]>,
    val_map: &BTreeMap<ValueId, u32>,
) -> Result<u32, ShaderError> {
    let total = usize::from(target.coord_components());
    let mut ids = [0u32; 4];
    for (i, (slot, opt_v)) in ids.iter_mut().zip(coords.iter()).take(total).enumerate() {
        *slot = match opt_v {
            Some(vid) => lookup_val(*vid, val_map)?,
            None if is_layer(target, i) => b.const_f32(0),
            None => {
                return Err(ShaderError::InvalidSpirv {
                    word_offset: 0,
                    reason: "missing texture coordinate component",
                });
            }
        };
    }
    let is_cube = matches!(target, TexTarget::ColorCube | TexTarget::ColorArrayCube);
    let is_unnorm = b.is_tex_unnormalized(rank) && !is_cube;
    let apply_dyn_aoffi = dyn_aoffi.is_some() && !is_cube;
    if is_unnorm || apply_dyn_aoffi {
        let lod0 = b.const_u32(0);
        let size_vec = emit_query_size_vec(b, target, rank, si_id, lod0);
        let size_comps = query_size_components(target);
        let spatial = usize::from(target.spatial_dims());
        let ty_i32 = if apply_dyn_aoffi { b.ty_i32() } else { 0 };
        for (i, coord_slot) in ids.iter_mut().enumerate().take(spatial) {
            let dim_u = if size_comps == 1 {
                size_vec
            } else {
                let d = b.alloc_id();
                push_op(
                    &mut b.body,
                    OP_COMPOSITE_EXTRACT,
                    &[b.ty_u32, d, size_vec, u32::try_from(i).unwrap_or(0)],
                );
                d
            };
            let dim_f = b.alloc_id();
            push_op(&mut b.body, OP_CONVERT_U_TO_F, &[b.ty_f32, dim_f, dim_u]);
            if let Some(aoffi_arr) = dyn_aoffi
                && let Some(off_vid) = aoffi_arr.get(i).copied().flatten()
            {
                let u_id = lookup_val(off_vid, val_map)?;
                let signed_id = b.alloc_id();
                push_op(&mut b.body, OP_BITCAST, &[ty_i32, signed_id, u_id]);
                let off_f = b.alloc_id();
                push_op(
                    &mut b.body,
                    OP_CONVERT_S_TO_F,
                    &[b.ty_f32, off_f, signed_id],
                );
                if is_unnorm {
                    let sum = b.alloc_id();
                    push_op(&mut b.body, OP_FADD, &[b.ty_f32, sum, *coord_slot, off_f]);
                    let norm = b.alloc_id();
                    push_op(&mut b.body, OP_FDIV, &[b.ty_f32, norm, sum, dim_f]);
                    *coord_slot = norm;
                } else {
                    let delta = b.alloc_id();
                    push_op(&mut b.body, OP_FDIV, &[b.ty_f32, delta, off_f, dim_f]);
                    let shifted = b.alloc_id();
                    push_op(
                        &mut b.body,
                        OP_FADD,
                        &[b.ty_f32, shifted, *coord_slot, delta],
                    );
                    *coord_slot = shifted;
                }
            } else if is_unnorm {
                let norm = b.alloc_id();
                push_op(&mut b.body, OP_FDIV, &[b.ty_f32, norm, *coord_slot, dim_f]);
                *coord_slot = norm;
            }
        }
    }
    if total == 1 {
        return Ok(ids[0]);
    }
    let ty = b.ty_vec_f32(u32::try_from(total).unwrap_or(2));
    let coord_id = b.alloc_id();
    let mut ops = Vec::with_capacity(total.saturating_add(2));
    ops.push(ty);
    ops.push(coord_id);
    ops.extend(ids.into_iter().take(total));
    push_op(&mut b.body, OP_COMPOSITE_CONSTRUCT, &ops);
    Ok(coord_id)
}

enum AoffiLowering {
    None,
    Operand(u32, u32),
    DynamicCoordOffset,
}

fn emit_aoffi_operand(
    b: &mut SpirvBuilder,
    target: TexTarget,
    offset: [Option<ValueId>; 3],
    allow_runtime_offset: bool,
    val_map: &BTreeMap<ValueId, u32>,
) -> Result<AoffiLowering, ShaderError> {
    let dims = usize::from(target.spatial_dims());
    if offset.iter().take(dims).all(Option::is_none) {
        return Ok(AoffiLowering::None);
    }
    let mut const_vals = [0i32; 3];
    let mut all_const = true;
    for (slot, opt_v) in const_vals.iter_mut().zip(offset.iter()).take(dims) {
        let vid = opt_v.ok_or(ShaderError::InvalidSpirv {
            word_offset: 0,
            reason: "incomplete AOFFI offset vector",
        })?;
        if let Some(c) = try_eval_const_i32(b.ir_program, vid) {
            *slot = c;
        } else {
            all_const = false;
            break;
        }
    }
    if all_const {
        if allow_runtime_offset
            && const_vals
                .iter()
                .take(dims)
                .any(|&v| !(-8..=7).contains(&v))
        {
            if !b.device_caps.supports_image_gather_extended {
                return Err(ShaderError::UnsupportedFeature {
                    offset: 0,
                    detail: "TLD4 AOFFI outside [-8, 7] requires VkPhysicalDeviceFeatures::shaderImageGatherExtended",
                });
            }
            b.capabilities
                .enable(SpvCapabilities::IMAGE_GATHER_EXTENDED);
        }
        if dims == 1 {
            let cid = b.const_i32(const_vals[0]);
            return Ok(AoffiLowering::Operand(IMAGE_OPERAND_CONST_OFFSET, cid));
        }
        let mut cids = Vec::with_capacity(dims);
        for &val in const_vals.iter().take(dims) {
            cids.push(b.const_i32(val));
        }
        let ty = b.ty_vec_i32(u32::try_from(dims).unwrap_or(2));
        let comp_id = b.const_composite(ty, &cids);
        return Ok(AoffiLowering::Operand(IMAGE_OPERAND_CONST_OFFSET, comp_id));
    }
    if !allow_runtime_offset {
        // SPIR-V OpImageSample* does not permit dynamic Offset operands; emulate Tegra dynamic
        // AOFFI texel offsets by shifting sample coordinates by `float(offset) / textureSize(lod=0)`.
        return Ok(AoffiLowering::DynamicCoordOffset);
    }
    if !b.device_caps.supports_image_gather_extended {
        return Err(ShaderError::UnsupportedFeature {
            offset: 0,
            detail: "dynamic TLD4 AOFFI requires VkPhysicalDeviceFeatures::shaderImageGatherExtended",
        });
    }
    b.capabilities
        .enable(SpvCapabilities::IMAGE_GATHER_EXTENDED);
    let ty_i32 = b.ty_i32();
    let mut i32_ids = [0u32; 3];
    for (slot, opt_v) in i32_ids.iter_mut().zip(offset.iter()).take(dims) {
        let vid = opt_v.ok_or(ShaderError::InvalidSpirv {
            word_offset: 0,
            reason: "incomplete AOFFI offset vector",
        })?;
        let u_id = lookup_val(vid, val_map)?;
        let s_id = b.alloc_id();
        push_op(&mut b.body, OP_BITCAST, &[ty_i32, s_id, u_id]);
        *slot = s_id;
    }
    let vec_ty = b.ty_vec_i32(u32::try_from(dims).unwrap_or(2));
    let vec_id = b.alloc_id();
    let mut ops = Vec::with_capacity(dims.saturating_add(2));
    ops.push(vec_ty);
    ops.push(vec_id);
    ops.extend(i32_ids.into_iter().take(dims));
    push_op(&mut b.body, OP_COMPOSITE_CONSTRUCT, &ops);
    Ok(AoffiLowering::Operand(IMAGE_OPERAND_OFFSET, vec_id))
}

#[expect(
    clippy::too_many_arguments,
    reason = "generalized SPIR-V sample emitter handles implicit/bias/explicit LOD, dref, and AOFFI"
)]
fn emit_sample_tex_general(
    b: &mut SpirvBuilder,
    cbuf_binding: Option<u32>,
    cbuf_byte_offset: u32,
    target: TexTarget,
    coords: [Option<ValueId>; 4],
    lod: TexLodMode,
    dref: Option<ValueId>,
    offset: [Option<ValueId>; 3],
    val_map: &BTreeMap<ValueId, u32>,
) -> Result<u32, ShaderError> {
    let is_implicit = matches!(lod, TexLodMode::Implicit | TexLodMode::Bias(_));
    if is_implicit && b.stage != ShaderStage::Fragment {
        return Err(ShaderError::InvalidSpirv {
            word_offset: 0,
            reason: "implicit-LOD SampleTex only valid in fragment stage",
        });
    }
    let (var_id, decl_target, rank) = b.lookup_tex_var(cbuf_binding, cbuf_byte_offset)?;
    if b.is_tex_buffer(decl_target, rank) {
        return Err(ShaderError::UnsupportedFeature {
            offset: 0,
            detail: "SampledBuffer only supports TLD fetch and TXQ size",
        });
    }
    let ty_si = b.ty_sampled_image_for_rank(decl_target, rank);
    let si_id = b.alloc_id();
    b.load_tex(ty_si, si_id, var_id)?;
    let aoffi = emit_aoffi_operand(b, target, offset, false, val_map)?;
    let dyn_aoffi = matches!(aoffi, AoffiLowering::DynamicCoordOffset).then_some(offset);
    let coord_id = emit_float_coord_vec(b, target, rank, si_id, coords, dyn_aoffi, val_map)?;

    let mut img_mask = 0u32;
    let mut extra = Vec::with_capacity(3);
    match lod {
        TexLodMode::Implicit => {}
        TexLodMode::Bias(bias_v) => {
            img_mask |= IMAGE_OPERAND_BIAS;
            extra.push(lookup_val(bias_v, val_map)?);
        }
        TexLodMode::ExplicitLod(lod_v) => {
            img_mask |= IMAGE_OPERAND_LOD;
            extra.push(lookup_val(lod_v, val_map)?);
        }
    }
    if let AoffiLowering::Operand(off_bit, off_id) = aoffi {
        img_mask |= off_bit;
        extra.push(off_id);
    }

    let (_, is_unsigned, is_signed) = b.tex_sampled_type_for_rank(rank);
    let sample_vec_ty = if is_unsigned {
        b.ty_vec4_u32
    } else if is_signed {
        b.ty_vec4_i32()
    } else {
        b.ty_vec4_f32
    };
    let res_id = b.alloc_id();
    let (opcode, res_ty) = match (dref.is_some(), is_implicit) {
        (false, true) => (OP_IMAGE_SAMPLE_IMPLICIT_LOD, sample_vec_ty),
        (false, false) => (OP_IMAGE_SAMPLE_EXPLICIT_LOD, sample_vec_ty),
        (true, true) => (OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD, b.ty_f32),
        (true, false) => (OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD, b.ty_f32),
    };
    let mut ops = Vec::with_capacity(extra.len().saturating_add(6));
    ops.push(res_ty);
    ops.push(res_id);
    ops.push(si_id);
    ops.push(coord_id);
    if let Some(dv) = dref {
        ops.push(lookup_val(dv, val_map)?);
    }
    if img_mask != 0 {
        ops.push(img_mask);
        ops.extend_from_slice(&extra);
    }
    push_op(&mut b.body, opcode, &ops);
    if dref.is_none() && (is_unsigned || is_signed) {
        let cast_id = b.alloc_id();
        push_op(&mut b.body, OP_BITCAST, &[b.ty_vec4_f32, cast_id, res_id]);
        Ok(cast_id)
    } else {
        Ok(res_id)
    }
}

/// The texel of the sample grid that holds `sample` of `pixel`. The bits of the sample number go
/// across and down in turns: 0 and 1 side by side, 2 and 3 under them, 4 to 7 to the right.
fn emit_sample_texel(b: &mut SpirvBuilder, pixel: [u32; 2], sample: u32) -> [u32; 2] {
    let grid = b.config.tex_sample_grid;
    let mut texel = pixel;
    for (axis, (slot, samples)) in (0_u32..).zip(texel.iter_mut().zip(grid)) {
        let bits = u32::from(samples).trailing_zeros();
        if bits == 0 {
            continue;
        }
        let shift = b.const_u32(bits);
        *slot = b.emit_u32_op(OP_SHIFT_LEFT_LOGICAL, *slot, shift);
        for bit in 0..bits {
            // Bit `2 * bit + axis` of the sample number becomes bit `bit` of the coordinate.
            let from = b.const_u32(bit.saturating_mul(2).saturating_add(axis));
            let one = b.const_u32(1);
            let to = b.const_u32(bit);
            let low = b.emit_u32_op(OP_SHIFT_RIGHT_LOGICAL, sample, from);
            let low = b.emit_u32_op(OP_BITWISE_AND, low, one);
            let part = b.emit_u32_op(OP_SHIFT_LEFT_LOGICAL, low, to);
            *slot = b.emit_u32_op(OP_BITWISE_OR, *slot, part);
        }
    }
    texel
}

#[expect(
    clippy::too_many_arguments,
    reason = "generalized SPIR-V fetch emitter handles 1D/2D/Array/3D/2DMS coords, LOD, sample, and AOFFI"
)]
fn emit_fetch_tex_general(
    b: &mut SpirvBuilder,
    cbuf_binding: Option<u32>,
    cbuf_byte_offset: u32,
    target: TexTarget,
    coords: [Option<ValueId>; 4],
    lod: ValueId,
    sample_index: Option<ValueId>,
    offset: [Option<ValueId>; 3],
    val_map: &BTreeMap<ValueId, u32>,
) -> Result<u32, ShaderError> {
    let (var_id, decl_target, rank) = b.lookup_tex_var(cbuf_binding, cbuf_byte_offset)?;
    let is_buf = b.is_tex_buffer(decl_target, rank);
    let ty_img = b.ty_image_for_rank(decl_target, rank);
    let (_, is_unsigned, is_signed) = b.tex_sampled_type_for_rank(rank);
    let fetch_vec_ty = if is_unsigned {
        b.ty_vec4_u32
    } else if is_signed {
        b.ty_vec4_i32()
    } else {
        b.ty_vec4_f32
    };
    let img_id = b.alloc_id();
    if is_buf {
        b.load_tex(ty_img, img_id, var_id)?;
    } else {
        let ty_si = b.ty_sampled_image_for_rank(decl_target, rank);
        let si_id = b.alloc_id();
        b.load_tex(ty_si, si_id, var_id)?;
        push_op(&mut b.body, OP_IMAGE, &[ty_img, img_id, si_id]);
    }

    let total = usize::from(target.coord_components());
    let spatial = usize::from(target.spatial_dims());
    let mut ids = [0u32; 4];
    for (i, (slot, opt_v)) in ids.iter_mut().zip(coords.iter()).take(total).enumerate() {
        let mut cid = match opt_v {
            Some(vid) => lookup_val(*vid, val_map)?,
            None if is_layer(target, i) => b.const_u32(0),
            None => {
                return Err(ShaderError::InvalidSpirv {
                    word_offset: 0,
                    reason: "missing fetch coordinate component",
                });
            }
        };
        // Add AOFFI directly in integer coordinates (supports both constant and dynamic offsets!).
        if i < spatial
            && let Some(&Some(off_v)) = offset.get(i)
        {
            let off_id = lookup_val(off_v, val_map)?;
            let added = b.alloc_id();
            push_op(&mut b.body, OP_IADD, &[b.ty_u32, added, cid, off_id]);
            cid = added;
        }
        *slot = cid;
    }
    if let Some(sample) = sample_index {
        let sample = lookup_val(sample, val_map)?;
        let [x, y, ..] = &mut ids;
        [*x, *y] = emit_sample_texel(b, [*x, *y], sample);
    }
    let coord_id = if total == 1 {
        ids[0]
    } else {
        let ty = b.ty_vec_u32(u32::try_from(total).unwrap_or(2));
        let cid = b.alloc_id();
        let mut ops = Vec::with_capacity(total.saturating_add(2));
        ops.push(ty);
        ops.push(cid);
        ops.extend(ids.into_iter().take(total));
        push_op(&mut b.body, OP_COMPOSITE_CONSTRUCT, &ops);
        cid
    };
    let raw_res_id = b.alloc_id();
    if is_buf {
        push_op(
            &mut b.body,
            OP_IMAGE_FETCH,
            &[fetch_vec_ty, raw_res_id, img_id, coord_id],
        );
    } else {
        let lod_id = lookup_val(lod, val_map)?;
        push_op(
            &mut b.body,
            OP_IMAGE_FETCH,
            &[
                fetch_vec_ty,
                raw_res_id,
                img_id,
                coord_id,
                IMAGE_OPERAND_LOD,
                lod_id,
            ],
        );
    }
    if is_unsigned || is_signed {
        let res_id = b.alloc_id();
        push_op(
            &mut b.body,
            OP_BITCAST,
            &[b.ty_vec4_f32, res_id, raw_res_id],
        );
        Ok(res_id)
    } else {
        Ok(raw_res_id)
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "generalized SPIR-V gather emitter handles color/dref gather and 6-bit AOFFI"
)]
fn emit_gather_tex_general(
    b: &mut SpirvBuilder,
    cbuf_binding: Option<u32>,
    cbuf_byte_offset: u32,
    target: TexTarget,
    coords: [Option<ValueId>; 4],
    component: u8,
    dref: Option<ValueId>,
    offset: [Option<ValueId>; 3],
    val_map: &BTreeMap<ValueId, u32>,
) -> Result<u32, ShaderError> {
    let (var_id, decl_target, rank) = b.lookup_tex_var(cbuf_binding, cbuf_byte_offset)?;
    if b.is_tex_buffer(decl_target, rank) {
        return Err(ShaderError::UnsupportedFeature {
            offset: 0,
            detail: "SampledBuffer only supports TLD fetch and TXQ size",
        });
    }
    let ty_si = b.ty_sampled_image_for_rank(decl_target, rank);
    let (_, is_unsigned, is_signed) = b.tex_sampled_type_for_rank(rank);
    let gather_vec_ty = if dref.is_none() && is_unsigned {
        b.ty_vec4_u32
    } else if dref.is_none() && is_signed {
        b.ty_vec4_i32()
    } else {
        b.ty_vec4_f32
    };
    let si_id = b.alloc_id();
    b.load_tex(ty_si, si_id, var_id)?;
    let coord_id = emit_float_coord_vec(b, target, rank, si_id, coords, None, val_map)?;

    let mut ops = Vec::with_capacity(8);
    let raw_res_id = b.alloc_id();
    ops.push(gather_vec_ty);
    ops.push(raw_res_id);
    ops.push(si_id);
    ops.push(coord_id);
    let opcode = if let Some(dv) = dref {
        ops.push(lookup_val(dv, val_map)?);
        OP_IMAGE_DREF_GATHER
    } else {
        ops.push(b.const_u32(u32::from(component & 3)));
        OP_IMAGE_GATHER
    };
    if let AoffiLowering::Operand(off_bit, off_id) =
        emit_aoffi_operand(b, target, offset, true, val_map)?
    {
        ops.push(off_bit);
        ops.push(off_id);
    }
    push_op(&mut b.body, opcode, &ops);
    if dref.is_none() && (is_unsigned || is_signed) {
        let res_id = b.alloc_id();
        push_op(
            &mut b.body,
            OP_BITCAST,
            &[b.ty_vec4_f32, res_id, raw_res_id],
        );
        Ok(res_id)
    } else {
        Ok(raw_res_id)
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "generalized SPIR-V gradient emitter handles 1D/2D/Array targets and AOFFI"
)]
fn emit_sample_tex_grad_general(
    b: &mut SpirvBuilder,
    cbuf_binding: Option<u32>,
    cbuf_byte_offset: u32,
    target: TexTarget,
    coords: [Option<ValueId>; 4],
    ddx: [Option<ValueId>; 3],
    ddy: [Option<ValueId>; 3],
    offset: [Option<ValueId>; 3],
    val_map: &BTreeMap<ValueId, u32>,
) -> Result<u32, ShaderError> {
    let (var_id, decl_target, rank) = b.lookup_tex_var(cbuf_binding, cbuf_byte_offset)?;
    if b.is_tex_buffer(decl_target, rank) {
        return Err(ShaderError::UnsupportedFeature {
            offset: 0,
            detail: "SampledBuffer only supports TLD fetch and TXQ size",
        });
    }
    let ty_si = b.ty_sampled_image_for_rank(decl_target, rank);
    let si_id = b.alloc_id();
    b.load_tex(ty_si, si_id, var_id)?;
    let aoffi = emit_aoffi_operand(b, target, offset, false, val_map)?;
    let dyn_aoffi = matches!(aoffi, AoffiLowering::DynamicCoordOffset).then_some(offset);
    let coord_id = emit_float_coord_vec(b, target, rank, si_id, coords, dyn_aoffi, val_map)?;

    let dims = usize::from(target.spatial_dims());
    let unnorm_size_f: Option<[u32; 3]> = if b.is_tex_unnormalized(rank)
        && !matches!(target, TexTarget::ColorCube | TexTarget::ColorArrayCube)
    {
        let lod0 = b.const_u32(0);
        let size_vec = emit_query_size_vec(b, target, rank, si_id, lod0);
        let size_comps = query_size_components(target);
        let mut f_dims = [0u32; 3];
        for (i, slot) in f_dims.iter_mut().enumerate().take(dims) {
            let dim_u = if size_comps == 1 {
                size_vec
            } else {
                let d = b.alloc_id();
                push_op(
                    &mut b.body,
                    OP_COMPOSITE_EXTRACT,
                    &[b.ty_u32, d, size_vec, u32::try_from(i).unwrap_or(0)],
                );
                d
            };
            let dim_f = b.alloc_id();
            push_op(&mut b.body, OP_CONVERT_U_TO_F, &[b.ty_f32, dim_f, dim_u]);
            *slot = dim_f;
        }
        Some(f_dims)
    } else {
        None
    };
    let build_grad =
        |b: &mut SpirvBuilder, arr: [Option<ValueId>; 3]| -> Result<u32, ShaderError> {
            let mut gids = [0u32; 3];
            for (i, (slot, opt_v)) in gids.iter_mut().zip(arr.iter()).take(dims).enumerate() {
                let vid = opt_v.ok_or(ShaderError::InvalidSpirv {
                    word_offset: 0,
                    reason: "missing gradient component",
                })?;
                let mut g = lookup_val(vid, val_map)?;
                if let Some(dim_f) = unnorm_size_f.and_then(|d| d.get(i).copied()) {
                    let norm = b.alloc_id();
                    push_op(&mut b.body, OP_FDIV, &[b.ty_f32, norm, g, dim_f]);
                    g = norm;
                }
                *slot = g;
            }
            if dims == 1 {
                return Ok(gids[0]);
            }
            let ty = b.ty_vec_f32(u32::try_from(dims).unwrap_or(2));
            let gid = b.alloc_id();
            let mut ops = Vec::with_capacity(dims.saturating_add(2));
            ops.push(ty);
            ops.push(gid);
            ops.extend(gids.into_iter().take(dims));
            push_op(&mut b.body, OP_COMPOSITE_CONSTRUCT, &ops);
            Ok(gid)
        };
    let horiz_grad = build_grad(b, ddx)?;
    let vert_grad = build_grad(b, ddy)?;
    let mut img_mask = IMAGE_OPERAND_GRAD;
    let mut extra = vec![horiz_grad, vert_grad];
    if let AoffiLowering::Operand(off_bit, off_id) = aoffi {
        img_mask |= off_bit;
        extra.push(off_id);
    }
    let (_, is_unsigned, is_signed) = b.tex_sampled_type_for_rank(rank);
    let sample_vec_ty = if is_unsigned {
        b.ty_vec4_u32
    } else if is_signed {
        b.ty_vec4_i32()
    } else {
        b.ty_vec4_f32
    };
    let res_id = b.alloc_id();
    let mut ops = Vec::with_capacity(extra.len().saturating_add(5));
    ops.push(sample_vec_ty);
    ops.push(res_id);
    ops.push(si_id);
    ops.push(coord_id);
    ops.push(img_mask);
    ops.extend_from_slice(&extra);
    push_op(&mut b.body, OP_IMAGE_SAMPLE_EXPLICIT_LOD, &ops);
    if is_unsigned || is_signed {
        let cast_id = b.alloc_id();
        push_op(&mut b.body, OP_BITCAST, &[b.ty_vec4_f32, cast_id, res_id]);
        Ok(cast_id)
    } else {
        Ok(res_id)
    }
}

/// Raw handle and target of a texture instruction that reads through the bindless heap.
const fn tex_inst_heap_access(inst: &Inst) -> Option<(ValueId, TexTarget)> {
    match *inst {
        Inst::SampleTex2d {
            heap_handle: Some(h),
            ..
        }
        | Inst::FetchTex2d {
            heap_handle: Some(h),
            ..
        }
        | Inst::SampleTex2dGrad {
            heap_handle: Some(h),
            ..
        }
        | Inst::QueryTex2dSize {
            heap_handle: Some(h),
            ..
        }
        | Inst::QueryTex2dLevels {
            heap_handle: Some(h),
            ..
        } => Some((h, TexTarget::Color2D)),
        Inst::SampleTex {
            heap_handle: Some(h),
            target,
            ..
        }
        | Inst::FetchTex {
            heap_handle: Some(h),
            target,
            ..
        }
        | Inst::GatherTex {
            heap_handle: Some(h),
            target,
            ..
        }
        | Inst::GatherTexPtp {
            heap_handle: Some(h),
            target,
            ..
        }
        | Inst::QueryTexLod {
            heap_handle: Some(h),
            target,
            ..
        }
        | Inst::SampleTexGrad {
            heap_handle: Some(h),
            target,
            ..
        } => Some((h, target)),
        _ => None,
    }
}

pub(super) fn emit_tex_inst(
    b: &mut SpirvBuilder,
    inst: &Inst,
    val_map: &BTreeMap<ValueId, u32>,
) -> Result<Option<u32>, ShaderError> {
    b.tex_heap = match tex_inst_heap_access(inst) {
        Some((handle, target)) => Some((lookup_val(handle, val_map)?, target)),
        None => None,
    };
    let res = emit_tex_inst_inner(b, inst, val_map);
    b.tex_heap = None;
    res
}

fn emit_tex_inst_inner(
    b: &mut SpirvBuilder,
    inst: &Inst,
    val_map: &BTreeMap<ValueId, u32>,
) -> Result<Option<u32>, ShaderError> {
    let res = match *inst {
        Inst::SampleTex2d {
            cbuf_binding,
            cbuf_byte_offset,
            heap_handle: _,
            coord_u,
            coord_v,
        } => emit_sample_tex_general(
            b,
            cbuf_binding,
            cbuf_byte_offset,
            TexTarget::Color2D,
            [Some(coord_u), Some(coord_v), None, None],
            TexLodMode::Implicit,
            None,
            [None; 3],
            val_map,
        )?,
        Inst::FetchTex2d {
            cbuf_binding,
            cbuf_byte_offset,
            heap_handle: _,
            coord_x,
            coord_y,
            lod,
        } => emit_fetch_tex_general(
            b,
            cbuf_binding,
            cbuf_byte_offset,
            TexTarget::Color2D,
            [Some(coord_x), Some(coord_y), None, None],
            lod,
            None,
            [None; 3],
            val_map,
        )?,
        Inst::SampleTex {
            cbuf_binding,
            cbuf_byte_offset,
            heap_handle: _,
            target,
            coords,
            lod,
            dref,
            offset,
        } => emit_sample_tex_general(
            b,
            cbuf_binding,
            cbuf_byte_offset,
            target,
            coords,
            lod,
            dref,
            offset,
            val_map,
        )?,
        Inst::FetchTex {
            cbuf_binding,
            cbuf_byte_offset,
            heap_handle: _,
            target,
            coords,
            lod,
            sample_index,
            offset,
        } => emit_fetch_tex_general(
            b,
            cbuf_binding,
            cbuf_byte_offset,
            target,
            coords,
            lod,
            sample_index,
            offset,
            val_map,
        )?,
        Inst::GatherTex {
            cbuf_binding,
            cbuf_byte_offset,
            heap_handle: _,
            target,
            coords,
            component,
            dref,
            offset,
        } => emit_gather_tex_general(
            b,
            cbuf_binding,
            cbuf_byte_offset,
            target,
            coords,
            component,
            dref,
            offset,
            val_map,
        )?,
        Inst::GatherTexPtp {
            cbuf_binding,
            cbuf_byte_offset,
            heap_handle: _,
            target,
            coords,
            component,
            dref,
            ptp_offsets,
        } => emit_gather_tex_ptp_inst(
            b,
            cbuf_binding,
            cbuf_byte_offset,
            target,
            coords,
            component,
            dref,
            ptp_offsets,
            val_map,
        )?,
        Inst::QueryTexLod {
            cbuf_binding,
            cbuf_byte_offset,
            heap_handle: _,
            target,
            coords,
        } => emit_query_tex_lod_inst(b, cbuf_binding, cbuf_byte_offset, target, coords, val_map)?,
        _ => return emit_tex_query_or_grad(b, inst, val_map),
    };
    Ok(Some(res))
}

pub(super) fn emit_tex_query_or_grad(
    b: &mut SpirvBuilder,
    inst: &Inst,
    val_map: &BTreeMap<ValueId, u32>,
) -> Result<Option<u32>, ShaderError> {
    let res = match *inst {
        Inst::SampleTex2dGrad {
            cbuf_binding,
            cbuf_byte_offset,
            heap_handle: _,
            coord_u,
            coord_v,
            ddx_x,
            ddx_y,
            ddy_x,
            ddy_y,
        } => emit_sample_tex_grad_general(
            b,
            cbuf_binding,
            cbuf_byte_offset,
            TexTarget::Color2D,
            [Some(coord_u), Some(coord_v), None, None],
            [Some(ddx_x), Some(ddx_y), None],
            [Some(ddy_x), Some(ddy_y), None],
            [None; 3],
            val_map,
        )?,
        Inst::SampleTexGrad {
            cbuf_binding,
            cbuf_byte_offset,
            heap_handle: _,
            target,
            coords,
            ddx,
            ddy,
            offset,
        } => emit_sample_tex_grad_general(
            b,
            cbuf_binding,
            cbuf_byte_offset,
            target,
            coords,
            ddx,
            ddy,
            offset,
            val_map,
        )?,
        Inst::QueryTex2dSize {
            cbuf_binding,
            cbuf_byte_offset,
            heap_handle: _,
            lod,
            component,
        } => {
            if component >= 3 {
                return Err(ShaderError::InvalidSpirv {
                    word_offset: 0,
                    reason: "invalid QueryTex2dSize component index",
                });
            }
            let (var_id, decl_target, rank) = b.lookup_tex_var(cbuf_binding, cbuf_byte_offset)?;
            let comps = query_size_components(decl_target);
            if u32::from(component) >= comps {
                b.const_u32(0)
            } else {
                let ll = lookup_val(lod, val_map)?;
                let size_id = if b.is_tex_buffer(decl_target, rank) {
                    let ty_img = b.ty_image_for_rank(decl_target, rank);
                    let img_id = b.alloc_id();
                    b.load_tex(ty_img, img_id, var_id)?;
                    emit_query_size_vec_from_img(b, decl_target, true, img_id, ll)
                } else {
                    let ty_si = b.ty_sampled_image_for_rank(decl_target, rank);
                    let si_id = b.alloc_id();
                    b.load_tex(ty_si, si_id, var_id)?;
                    emit_query_size_vec(b, decl_target, rank, si_id, ll)
                };
                if comps == 1 {
                    size_id
                } else {
                    let res_id = b.alloc_id();
                    push_op(
                        &mut b.body,
                        OP_COMPOSITE_EXTRACT,
                        &[b.ty_u32, res_id, size_id, u32::from(component)],
                    );
                    match b.config.tex_sample_grid.get(usize::from(component)) {
                        Some(&samples) if decl_target.is_ms() && samples > 1 => {
                            let shift = b.const_u32(u32::from(samples).trailing_zeros());
                            b.emit_u32_op(OP_SHIFT_RIGHT_LOGICAL, res_id, shift)
                        }
                        _ => res_id,
                    }
                }
            }
        }
        Inst::QueryTex2dLevels {
            cbuf_binding,
            cbuf_byte_offset,
            heap_handle: _,
        } => {
            let (var_id, decl_target, rank) = b.lookup_tex_var(cbuf_binding, cbuf_byte_offset)?;
            if decl_target.is_ms() || b.is_tex_buffer(decl_target, rank) {
                // SPIR-V forbids OpImageQueryLevels on MS=1 or Dim=Buffer images.
                b.const_u32(1)
            } else {
                b.capabilities.enable(SpvCapabilities::IMAGE_QUERY);
                let ty_si = b.ty_sampled_image_for_rank(decl_target, rank);
                let ty_img = b.ty_image_for_rank(decl_target, rank);
                let si_id = b.alloc_id();
                let img_id = b.alloc_id();
                let res_id = b.alloc_id();
                b.load_tex(ty_si, si_id, var_id)?;
                push_op(&mut b.body, OP_IMAGE, &[ty_img, img_id, si_id]);
                push_op(
                    &mut b.body,
                    OP_IMAGE_QUERY_LEVELS,
                    &[b.ty_u32, res_id, img_id],
                );
                res_id
            }
        }
        Inst::Vec4ExtractF32 { vec, component } => {
            if component >= 4 {
                return Err(ShaderError::InvalidSpirv {
                    word_offset: 0,
                    reason: "invalid Vec4F32 component index",
                });
            }
            let lv = lookup_val(vec, val_map)?;
            let res_id = b.alloc_id();
            push_op(
                &mut b.body,
                OP_COMPOSITE_EXTRACT,
                &[b.ty_f32, res_id, lv, u32::from(component)],
            );
            res_id
        }
        _ => return Ok(None),
    };
    Ok(Some(res))
}

#[expect(
    clippy::too_many_arguments,
    reason = "PTP gather helper mirrors GatherTexPtp IR fields"
)]
fn emit_gather_tex_ptp_inst(
    b: &mut SpirvBuilder,
    cbuf_binding: Option<u32>,
    cbuf_byte_offset: u32,
    target: TexTarget,
    coords: [Option<ValueId>; 4],
    component: u8,
    dref: Option<ValueId>,
    ptp_offsets: [[i32; 2]; 4],
    val_map: &BTreeMap<ValueId, u32>,
) -> Result<u32, ShaderError> {
    if !b.device_caps.supports_image_gather_extended {
        return Err(ShaderError::UnsupportedFeature {
            offset: 0,
            detail: "TLD4.PTP ConstOffsets requires shaderImageGatherExtended",
        });
    }
    b.capabilities
        .enable(SpvCapabilities::IMAGE_GATHER_EXTENDED);
    let (var_id, decl_target, rank) = b.lookup_tex_var(cbuf_binding, cbuf_byte_offset)?;
    if b.is_tex_buffer(decl_target, rank) {
        return Err(ShaderError::UnsupportedFeature {
            offset: 0,
            detail: "SampledBuffer only supports TLD fetch and TXQ size",
        });
    }
    let ty_si = b.ty_sampled_image_for_rank(decl_target, rank);
    let (_, is_unsigned, is_signed) = b.tex_sampled_type_for_rank(rank);
    let gather_vec_ty = if dref.is_none() && is_unsigned {
        b.ty_vec4_u32
    } else if dref.is_none() && is_signed {
        b.ty_vec4_i32()
    } else {
        b.ty_vec4_f32
    };
    let si_id = b.alloc_id();
    b.load_tex(ty_si, si_id, var_id)?;
    let coord_id = emit_float_coord_vec(b, target, rank, si_id, coords, None, val_map)?;
    let ty_ivec2 = b.ty_vec_i32(2);
    let len4 = b.const_u32(4);
    let ty_arr = b.intern_type(SpvTypeKey::Array {
        elem: ty_ivec2,
        len_const: len4,
    });
    let mut pair_ids = [0u32; 4];
    for (slot, &[ox, oy]) in pair_ids.iter_mut().zip(ptp_offsets.iter()) {
        let cx = b.const_i32(ox);
        let cy = b.const_i32(oy);
        *slot = b.const_composite(ty_ivec2, &[cx, cy]);
    }
    let offsets_const = b.const_composite(ty_arr, &pair_ids);
    let raw_res_id = b.alloc_id();
    let mut ops = Vec::with_capacity(8);
    ops.push(gather_vec_ty);
    ops.push(raw_res_id);
    ops.push(si_id);
    ops.push(coord_id);
    let opcode = if let Some(dv) = dref {
        ops.push(lookup_val(dv, val_map)?);
        OP_IMAGE_DREF_GATHER
    } else {
        ops.push(b.const_u32(u32::from(component & 3)));
        OP_IMAGE_GATHER
    };
    ops.push(IMAGE_OPERAND_CONST_OFFSETS);
    ops.push(offsets_const);
    push_op(&mut b.body, opcode, &ops);
    if dref.is_none() && (is_unsigned || is_signed) {
        let res_id = b.alloc_id();
        push_op(
            &mut b.body,
            OP_BITCAST,
            &[b.ty_vec4_f32, res_id, raw_res_id],
        );
        Ok(res_id)
    } else {
        Ok(raw_res_id)
    }
}

fn emit_query_tex_lod_inst(
    b: &mut SpirvBuilder,
    cbuf_binding: Option<u32>,
    cbuf_byte_offset: u32,
    target: TexTarget,
    coords: [Option<ValueId>; 4],
    val_map: &BTreeMap<ValueId, u32>,
) -> Result<u32, ShaderError> {
    if b.stage != ShaderStage::Fragment {
        return Err(ShaderError::InvalidSpirv {
            word_offset: 0,
            reason: "OpImageQueryLod only valid in fragment stage",
        });
    }
    b.capabilities.enable(SpvCapabilities::IMAGE_QUERY);
    let (var_id, decl_target, rank) = b.lookup_tex_var(cbuf_binding, cbuf_byte_offset)?;
    if decl_target.is_ms() || b.is_tex_buffer(decl_target, rank) {
        return Err(ShaderError::UnsupportedFeature {
            offset: 0,
            detail: "OpImageQueryLod not valid on multisampled or buffer textures",
        });
    }
    let ty_si = b.ty_sampled_image_for_rank(decl_target, rank);
    let si_id = b.alloc_id();
    b.load_tex(ty_si, si_id, var_id)?;
    let spatial = usize::from(target.spatial_dims());
    let coord_id = if spatial == 1 {
        let vid = coords[0].ok_or(ShaderError::InvalidSpirv {
            word_offset: 0,
            reason: "missing QueryTexLod coordinate",
        })?;
        lookup_val(vid, val_map)?
    } else {
        let mut ids = [0u32; 3];
        for (slot, opt_v) in ids.iter_mut().zip(coords.iter()).take(spatial) {
            let vid = opt_v.ok_or(ShaderError::InvalidSpirv {
                word_offset: 0,
                reason: "missing QueryTexLod coordinate component",
            })?;
            *slot = lookup_val(vid, val_map)?;
        }
        let vec_ty = b.ty_vec_f32(u32::try_from(spatial).unwrap_or(2));
        let cid = b.alloc_id();
        let mut ops = Vec::with_capacity(spatial.saturating_add(2));
        ops.push(vec_ty);
        ops.push(cid);
        ops.extend(ids.into_iter().take(spatial));
        push_op(&mut b.body, OP_COMPOSITE_CONSTRUCT, &ops);
        cid
    };
    let v2_ty = b.ty_vec_f32(2);
    let lod_v2 = b.alloc_id();
    push_op(
        &mut b.body,
        OP_IMAGE_QUERY_LOD,
        &[v2_ty, lod_v2, si_id, coord_id],
    );
    let l0 = b.alloc_id();
    let l1 = b.alloc_id();
    push_op(
        &mut b.body,
        OP_COMPOSITE_EXTRACT,
        &[b.ty_f32, l0, lod_v2, 0],
    );
    push_op(
        &mut b.body,
        OP_COMPOSITE_EXTRACT,
        &[b.ty_f32, l1, lod_v2, 1],
    );
    let z = b.const_f32(0);
    let res_id = b.alloc_id();
    push_op(
        &mut b.body,
        OP_COMPOSITE_CONSTRUCT,
        &[b.ty_vec4_f32, res_id, l0, l1, z, z],
    );
    Ok(res_id)
}

pub(super) fn emit_store_attr_inst(
    b: &mut SpirvBuilder<'_>,
    attr: AttrId,
    value: ValueId,
    val_map: &BTreeMap<ValueId, u32>,
) -> Result<(), ShaderError> {
    let (key, comp) = output_var_key(b.stage, attr).ok_or(ShaderError::InvalidSpirv {
        word_offset: 0,
        reason: "invalid output attribute for stage",
    })?;
    if key == VarKey::OutputPointSize {
        if b.stage == ShaderStage::Vertex && b.config.fixed_state_point_size.is_some() {
            return Ok(());
        }
        let var_id = b.declare_io_var(key)?;
        let src_id = lookup_val(value, val_map)?;
        push_op(&mut b.body, OP_STORE, &[var_id, src_id]);
        return Ok(());
    }
    if key == VarKey::OutputFragDepth {
        let var_id = b.declare_io_var(key)?;
        let src_id = lookup_val(value, val_map)?;
        let out_id = if b.stage == ShaderStage::Fragment && b.config.quantize_frag_depth_unorm24 {
            emit_quantize_unorm24_value(b, src_id)
        } else {
            src_id
        };
        push_op(&mut b.body, OP_STORE, &[var_id, out_id]);
        return Ok(());
    }
    if matches!(
        key,
        VarKey::OutputLayer | VarKey::OutputViewportIndex | VarKey::OutputPrimitiveId
    ) {
        let var_id = b.declare_io_var(key)?;
        let src_id = lookup_val(value, val_map)?;
        let ty_i32 = b.ty_i32();
        let i32_id = b.alloc_id();
        push_op(&mut b.body, OP_BITCAST, &[ty_i32, i32_id, src_id]);
        push_op(&mut b.body, OP_STORE, &[var_id, i32_id]);
        return Ok(());
    }
    if key == VarKey::OutputSampleMask {
        let var_id = b.declare_io_var(key)?;
        let src_id = lookup_val(value, val_map)?;
        let idx_id = b.const_u32(0);
        let ptr_ty = b.ty_ptr_out_u32();
        let ptr_id = b.alloc_id();
        push_op(
            &mut b.body,
            OP_ACCESS_CHAIN,
            &[ptr_ty, ptr_id, var_id, idx_id],
        );
        push_op(&mut b.body, OP_STORE, &[ptr_id, src_id]);
        return Ok(());
    }
    if let VarKey::OutputGeneric(loc) = key
        && b.xfb_has_generic(loc)
    {
        let slots = b.declare_output_generic_split(loc)?;
        let slot = slots
            .get(usize::try_from(comp).unwrap_or(4))
            .copied()
            .ok_or(ShaderError::InvalidSpirv {
                word_offset: 0,
                reason: "split generic output component out of range",
            })?;
        let src_id = lookup_val(value, val_map)?;
        if slot.num_comps == 1 {
            push_op(&mut b.body, OP_STORE, &[slot.var_id, src_id]);
        } else {
            let local_comp = comp.saturating_sub(u32::from(slot.first_comp));
            let idx_id = b.const_u32(local_comp);
            let ptr_id = b.alloc_id();
            push_op(
                &mut b.body,
                OP_ACCESS_CHAIN,
                &[b.ty_ptr_out_f32, ptr_id, slot.var_id, idx_id],
            );
            push_op(&mut b.body, OP_STORE, &[ptr_id, src_id]);
        }
        return Ok(());
    }
    let var_id = b.declare_io_var(key)?;
    let src_id = lookup_val(value, val_map)?;
    let idx_id = b.const_u32(comp);
    let out_ty = match key {
        VarKey::OutputColor(rt) => b.color_output_type(rt)?,
        _ => ColorOutputType::Float,
    };
    let (ptr_ty, store_val) = match out_ty {
        ColorOutputType::Float => (b.ty_ptr_out_f32, src_id),
        ColorOutputType::Uint => {
            let bc_id = b.alloc_id();
            push_op(&mut b.body, OP_BITCAST, &[b.ty_u32, bc_id, src_id]);
            (b.ty_ptr_out_u32(), bc_id)
        }
        ColorOutputType::Sint => {
            let ty_i32 = b.ty_i32();
            let bc_id = b.alloc_id();
            push_op(&mut b.body, OP_BITCAST, &[ty_i32, bc_id, src_id]);
            (b.ty_ptr_out_i32(), bc_id)
        }
    };
    let ptr_id = b.alloc_id();
    push_op(
        &mut b.body,
        OP_ACCESS_CHAIN,
        &[ptr_ty, ptr_id, var_id, idx_id],
    );
    push_op(&mut b.body, OP_STORE, &[ptr_id, store_val]);
    Ok(())
}

pub(super) fn emit_store_attr_vertex_inst(
    b: &mut SpirvBuilder<'_>,
    attr: AttrId,
    _vertex: ValueId,
    value: ValueId,
    val_map: &BTreeMap<ValueId, u32>,
) -> Result<(), ShaderError> {
    if b.stage != ShaderStage::TessControl {
        return Err(ShaderError::InvalidSpirv {
            word_offset: 0,
            reason: "StoreAttrVertex only valid in tessellation control stage",
        });
    }
    let (key, comp) = output_var_key(b.stage, attr).ok_or(ShaderError::InvalidSpirv {
        word_offset: 0,
        reason: "invalid per-vertex output attribute for tessellation control stage",
    })?;
    let var_id = b.declare_io_var(key)?;
    // Per Vulkan/SPIR-V TessellationControl rules (`Vibeden OutputAccessChain`), per-vertex
    // outputs must be indexed by `BuiltIn InvocationId` rather than an unbounded guest register.
    let inv_var = b.declare_io_var(VarKey::InputInvocationId)?;
    let inv_id = b.alloc_id();
    push_op(&mut b.body, OP_LOAD, &[b.ty_u32, inv_id, inv_var]);
    let src_id = lookup_val(value, val_map)?;
    let ptr_id = b.alloc_id();
    if key == VarKey::OutputPointSize {
        push_op(
            &mut b.body,
            OP_ACCESS_CHAIN,
            &[b.ty_ptr_out_f32, ptr_id, var_id, inv_id],
        );
    } else {
        let comp_id = b.const_u32(comp);
        push_op(
            &mut b.body,
            OP_ACCESS_CHAIN,
            &[b.ty_ptr_out_f32, ptr_id, var_id, inv_id, comp_id],
        );
    }
    push_op(&mut b.body, OP_STORE, &[ptr_id, src_id]);
    Ok(())
}

const Z24_MAX_F32_BITS: u32 = 16_777_215.0_f32.to_bits();
const POW2_NEG24_F32_BITS: u32 = 0x3380_0000;
const F32_ABS_MASK: u32 = 0x7FFF_FFFF;
const F32_INF_EXP_BITS: u32 = 0x7F80_0000;

/// Emits the entry-block Fragment prologue quantizing `gl_FragCoord.z` into `BuiltIn FragDepth`
/// with exact 24-bit UNORM spacing for host devices emulating `D24_UNORM_S8_UINT` via
/// `D32_SFLOAT_S8_UINT`.
///
/// Returns `true` when any block instruction explicitly stores `AttrId::FragDepth`.
pub(super) fn ir_writes_frag_depth(program: &IrProgram) -> bool {
    program.blocks.iter().any(|blk| {
        blk.insts.iter().any(|n| {
            matches!(
                n.inst,
                Inst::StoreAttr {
                    attr: AttrId::FragDepth,
                    ..
                }
            )
        })
    })
}

/// Emits exact 24-bit UNORM quantization of an `f32` depth value `raw_z` (`D-Δ14-1` §2/§3.1),
/// guarding non-finite values bitwise and decorating all 4 FP ops with `NoContraction`.
fn emit_quantize_unorm24_value(b: &mut SpirvBuilder<'_>, raw_z: u32) -> u32 {
    // Bitwise non-finite guard ((bits & 0x7FFF_FFFF) >= 0x7F80_0000 -> 0.0) stays immune to
    // fast-math/nnan assumptions and aligns NaN / +/-Inf handling with CPU UNORM24 conversion.
    let abs_mask = b.const_u32(F32_ABS_MASK);
    let inf_exp = b.const_u32(F32_INF_EXP_BITS);
    let zero_f = b.const_f32(0.0_f32.to_bits());
    let one_f = b.const_f32(1.0_f32.to_bits());
    let z24_max_f = b.const_f32(Z24_MAX_F32_BITS);
    let pow2_neg24 = b.const_f32(POW2_NEG24_F32_BITS);

    let bits = b.alloc_id();
    push_op(&mut b.body, OP_BITCAST, &[b.ty_u32, bits, raw_z]);
    let abs_bits = b.alloc_id();
    push_op(
        &mut b.body,
        OP_BITWISE_AND,
        &[b.ty_u32, abs_bits, bits, abs_mask],
    );
    let is_non_finite = b.alloc_id();
    push_op(
        &mut b.body,
        OP_UGREATER_THAN_EQUAL,
        &[b.ty_bool, is_non_finite, abs_bits, inf_exp],
    );
    let finite_z = b.alloc_id();
    push_op(
        &mut b.body,
        OP_SELECT,
        &[b.ty_f32, finite_z, is_non_finite, zero_f, raw_z],
    );

    let clamped_lo = b.alloc_id();
    push_op(
        &mut b.body,
        OP_EXT_INST,
        &[
            b.ty_f32,
            clamped_lo,
            b.glsl_ext_id,
            GLSL_FMAX,
            finite_z,
            zero_f,
        ],
    );
    let clamped = b.alloc_id();
    push_op(
        &mut b.body,
        OP_EXT_INST,
        &[
            b.ty_f32,
            clamped,
            b.glsl_ext_id,
            GLSL_FMIN,
            clamped_lo,
            one_f,
        ],
    );

    // `NoContraction` prevents reassociation (e.g. AMD LLPC) from folding `t + (t * 2^-24)`
    // into `t * (1.0 + 2^-24) == t`, which would drop the low ULP across 2^24 values.
    let scaled = b.alloc_id();
    push_op(
        &mut b.annotations,
        OP_DECORATE,
        &[scaled, DEC_NO_CONTRACTION],
    );
    push_op(
        &mut b.body,
        OP_FMUL,
        &[b.ty_f32, scaled, clamped, z24_max_f],
    );

    let rounded = b.alloc_id();
    push_op(
        &mut b.body,
        OP_EXT_INST,
        &[b.ty_f32, rounded, b.glsl_ext_id, GLSL_ROUND_EVEN, scaled],
    );

    let t = b.alloc_id();
    push_op(&mut b.annotations, OP_DECORATE, &[t, DEC_NO_CONTRACTION]);
    push_op(&mut b.body, OP_FMUL, &[b.ty_f32, t, rounded, pow2_neg24]);

    let t2 = b.alloc_id();
    push_op(&mut b.annotations, OP_DECORATE, &[t2, DEC_NO_CONTRACTION]);
    push_op(&mut b.body, OP_FMUL, &[b.ty_f32, t2, t, pow2_neg24]);

    let quantized = b.alloc_id();
    push_op(
        &mut b.annotations,
        OP_DECORATE,
        &[quantized, DEC_NO_CONTRACTION],
    );
    push_op(&mut b.body, OP_FADD, &[b.ty_f32, quantized, t, t2]);
    quantized
}

/// Must run strictly after all `StorageClass Function` `OpVariable` declarations in `blk_idx == 0`
/// per SPIR-V §2.16.1.
pub(super) fn emit_frag_depth_unorm24_prologue(
    b: &mut SpirvBuilder<'_>,
    frag_coord_var: u32,
    frag_depth_var: u32,
) {
    let idx_z = b.const_u32(2);
    let ptr_z = b.alloc_id();
    let raw_z = b.alloc_id();
    push_op(
        &mut b.body,
        OP_ACCESS_CHAIN,
        &[b.ty_ptr_in_f32, ptr_z, frag_coord_var, idx_z],
    );
    push_op(&mut b.body, OP_LOAD, &[b.ty_f32, raw_z, ptr_z]);
    let quantized = emit_quantize_unorm24_value(b, raw_z);
    push_op(&mut b.body, OP_STORE, &[frag_depth_var, quantized]);
}

#[cfg(test)]
mod tests {
    use super::try_eval_const_i32;
    use crate::backend::spirv::emit::emit_spirv_with_config;
    use crate::backend::spirv::ops::{
        IMAGE_OPERAND_CONST_OFFSET, IMAGE_OPERAND_OFFSET, OP_IADD, OP_IMAGE_GATHER,
        OP_IMAGE_QUERY_SIZE_LOD, OP_IMAGE_SAMPLE_IMPLICIT_LOD, OP_TYPE_IMAGE,
    };
    use crate::contract::{ShaderError, ShaderStage, TranslateConfig};
    use crate::ir::pass::{IrPassBudget, collect_resources};
    use crate::ir::{Inst, IrProgram, IrType, TexLodMode, TexTarget};

    fn has_opcode(words: &[u32], target_op: u16) -> bool {
        let target = u32::from(target_op);
        let mut idx = 5usize;
        while idx < words.len() {
            let wc = (words[idx] >> 16) as usize;
            let op = words[idx] & 0xFFFF;
            if wc == 0 || idx.saturating_add(wc) > words.len() {
                break;
            }
            if op == target {
                return true;
            }
            idx = idx.saturating_add(wc);
        }
        false
    }

    #[test]
    fn try_eval_const_i32_and_aoffi_unnorm_ms_gather_emission() {
        // 1. Direct unit tests on try_eval_const_i32 (ConstU32 + BitFieldExtract signed/unsigned/invalid).
        let mut prog = IrProgram::new(ShaderStage::Fragment);
        let blk = prog.new_block();
        let c_val = prog.emit(blk, Some(IrType::U32), Inst::ConstU32(0x0000_3F05));
        let off0 = prog.emit(blk, Some(IrType::U32), Inst::ConstU32(0));
        let off8 = prog.emit(blk, Some(IrType::U32), Inst::ConstU32(8));
        let w6 = prog.emit(blk, Some(IrType::U32), Inst::ConstU32(6));
        let w4 = prog.emit(blk, Some(IrType::U32), Inst::ConstU32(4));
        let w0 = prog.emit(blk, Some(IrType::U32), Inst::ConstU32(0));
        let w32 = prog.emit(blk, Some(IrType::U32), Inst::ConstU32(32));
        let w33 = prog.emit(blk, Some(IrType::U32), Inst::ConstU32(33));
        let bfe_pos6 = prog.emit(
            blk,
            Some(IrType::U32),
            Inst::BitFieldExtract {
                base: c_val,
                offset: off0,
                count: w6,
                signed: true,
            },
        );
        let bfe_neg6 = prog.emit(
            blk,
            Some(IrType::U32),
            Inst::BitFieldExtract {
                base: c_val,
                offset: off8,
                count: w6,
                signed: true,
            },
        );
        let bfe_neg4 = prog.emit(
            blk,
            Some(IrType::U32),
            Inst::BitFieldExtract {
                base: c_val,
                offset: off8,
                count: w4,
                signed: true,
            },
        );
        let bfe_uns6 = prog.emit(
            blk,
            Some(IrType::U32),
            Inst::BitFieldExtract {
                base: c_val,
                offset: off8,
                count: w6,
                signed: false,
            },
        );
        let bfe_w0 = prog.emit(
            blk,
            Some(IrType::U32),
            Inst::BitFieldExtract {
                base: c_val,
                offset: off0,
                count: w0,
                signed: true,
            },
        );
        let bfe_w32 = prog.emit(
            blk,
            Some(IrType::U32),
            Inst::BitFieldExtract {
                base: c_val,
                offset: off0,
                count: w32,
                signed: true,
            },
        );
        let bfe_w33 = prog.emit(
            blk,
            Some(IrType::U32),
            Inst::BitFieldExtract {
                base: c_val,
                offset: off0,
                count: w33,
                signed: true,
            },
        );
        let bfe_w32_off8 = prog.emit(
            blk,
            Some(IrType::U32),
            Inst::BitFieldExtract {
                base: c_val,
                offset: off8,
                count: w32,
                signed: true,
            },
        );
        assert_eq!(try_eval_const_i32(&prog, c_val), Some(0x3F05));
        assert_eq!(try_eval_const_i32(&prog, bfe_pos6), Some(5));
        assert_eq!(try_eval_const_i32(&prog, bfe_neg6), Some(-1));
        assert_eq!(try_eval_const_i32(&prog, bfe_neg4), Some(-1));
        assert_eq!(try_eval_const_i32(&prog, bfe_uns6), Some(0x3F));
        assert_eq!(try_eval_const_i32(&prog, bfe_w0), None);
        assert_eq!(try_eval_const_i32(&prog, bfe_w32), Some(0x3F05));
        assert_eq!(try_eval_const_i32(&prog, bfe_w32_off8), Some(0x3F));
        assert_eq!(try_eval_const_i32(&prog, bfe_w33), None);
    }

    #[test]
    fn try_eval_const_i32_bitcast_select_and_depth_cap() {
        let mut prog = IrProgram::new(ShaderStage::Fragment);
        let blk = prog.new_block();
        // BitcastF32ToU32(ConstF32), Select with matching/differing const arms, and depth cap.
        let cf = prog.emit(blk, Some(IrType::F32), Inst::ConstF32(1.0_f32.to_bits()));
        let bc_f = prog.emit(blk, Some(IrType::U32), Inst::BitcastF32ToU32(cf));
        assert_eq!(try_eval_const_i32(&prog, bc_f), Some(0x3F80_0000));
        let dyn_f = prog.emit(
            blk,
            Some(IrType::F32),
            Inst::LoadCbuf {
                binding: 0,
                byte_offset: 0,
            },
        );
        let bc_dyn = prog.emit(blk, Some(IrType::U32), Inst::BitcastF32ToU32(dyn_f));
        assert_eq!(try_eval_const_i32(&prog, bc_dyn), None);

        let cond = prog.emit(blk, Some(IrType::U1), Inst::ConstBool(true));
        let c7_a = prog.emit(blk, Some(IrType::U32), Inst::ConstU32(7));
        let c7_b = prog.emit(blk, Some(IrType::U32), Inst::ConstU32(7));
        let c8 = prog.emit(blk, Some(IrType::U32), Inst::ConstU32(8));
        let sel_eq = prog.emit(
            blk,
            Some(IrType::U32),
            Inst::Select {
                ty: IrType::U32,
                cond,
                if_true: c7_a,
                if_false: c7_b,
            },
        );
        let sel_ne = prog.emit(
            blk,
            Some(IrType::U32),
            Inst::Select {
                ty: IrType::U32,
                cond,
                if_true: c7_a,
                if_false: c8,
            },
        );
        assert_eq!(try_eval_const_i32(&prog, sel_eq), Some(7));
        assert_eq!(try_eval_const_i32(&prog, sel_ne), None);
        // 16-deep Select chain exhausts depth cap -> None.
        let mut chain = c7_a;
        for _ in 0..16 {
            chain = prog.emit(
                blk,
                Some(IrType::U32),
                Inst::Select {
                    ty: IrType::U32,
                    cond,
                    if_true: chain,
                    if_false: chain,
                },
            );
        }
        assert_eq!(try_eval_const_i32(&prog, chain), None);
    }

    #[test]
    fn emit_io_aoffi_unnorm_ms_and_gather_emission() {
        let mut budget = IrPassBudget::new(256);
        let mut sample_const = IrProgram::new(ShaderStage::Fragment);
        let blk_sc = sample_const.new_block();
        let f05 = sample_const.emit(blk_sc, Some(IrType::F32), Inst::ConstF32(0.5_f32.to_bits()));
        let ox = sample_const.emit(blk_sc, Some(IrType::U32), Inst::ConstU32(1));
        let oy = sample_const.emit(blk_sc, Some(IrType::U32), Inst::ConstU32(2));
        sample_const.emit(
            blk_sc,
            Some(IrType::Vec4F32),
            Inst::SampleTex {
                cbuf_binding: None,
                cbuf_byte_offset: 0,
                heap_handle: None,
                target: TexTarget::Color2D,
                coords: [Some(f05), Some(f05), None, None],
                lod: TexLodMode::Implicit,
                dref: None,
                offset: [Some(ox), Some(oy), None],
            },
        );
        sample_const.emit(blk_sc, None, Inst::Return);
        collect_resources(&mut sample_const, &mut budget).unwrap();
        let cfg_norm = TranslateConfig::default();
        let spv_norm =
            emit_spirv_with_config(&sample_const, &cfg_norm.device_caps, &cfg_norm).unwrap();
        assert!(!has_opcode(&spv_norm, OP_IMAGE_QUERY_SIZE_LOD));
        let mut found_const_off = false;
        let mut pos = 5usize;
        while pos < spv_norm.len() {
            let wc = (spv_norm[pos] >> 16) as usize;
            if (spv_norm[pos] & 0xFFFF) == u32::from(OP_IMAGE_SAMPLE_IMPLICIT_LOD)
                && wc >= 7
                && (spv_norm[pos + 5] & IMAGE_OPERAND_CONST_OFFSET) != 0
            {
                found_const_off = true;
            }
            pos += wc.max(1);
        }
        assert!(found_const_off);

        let mut cfg_u0 = cfg_norm.clone();
        cfg_u0.unnormalized_tex_mask = 1u128;
        let spv_u0 = emit_spirv_with_config(&sample_const, &cfg_u0.device_caps, &cfg_u0).unwrap();
        assert!(has_opcode(&spv_u0, OP_IMAGE_QUERY_SIZE_LOD));
        let mut cfg_u1 = cfg_norm;
        cfg_u1.unnormalized_tex_mask = 2u128;
        let spv_u1 = emit_spirv_with_config(&sample_const, &cfg_u1.device_caps, &cfg_u1).unwrap();
        assert!(!has_opcode(&spv_u1, OP_IMAGE_QUERY_SIZE_LOD));
        // Color2D must NOT emit CAP_SAMPLED_CUBE_ARRAY (34).
        let has_cube_arr_cap = spv_norm
            .windows(2)
            .any(|w| w[0] == ((2 << 16) | 0x0011) && w[1] == 34);
        assert!(!has_cube_arr_cap);
        // Two textures: rank 1 with mask 2u128 emits OpImageQuerySizeLod (kills >> -> <<).
        let mut two_tex = IrProgram::new(ShaderStage::Fragment);
        let blk_t = two_tex.new_block();
        let f05 = two_tex.emit(blk_t, Some(IrType::F32), Inst::ConstF32(0.5_f32.to_bits()));
        for off in [0u32, 4] {
            two_tex.emit(
                blk_t,
                Some(IrType::Vec4F32),
                Inst::SampleTex {
                    cbuf_binding: None,
                    cbuf_byte_offset: off,
                    heap_handle: None,
                    target: TexTarget::Color2D,
                    coords: [Some(f05), Some(f05), None, None],
                    lod: TexLodMode::Implicit,
                    dref: None,
                    offset: [None; 3],
                },
            );
        }
        two_tex.emit(blk_t, None, Inst::Return);
        collect_resources(&mut two_tex, &mut budget).unwrap();
        let spv_rank1 = emit_spirv_with_config(&two_tex, &cfg_u1.device_caps, &cfg_u1).unwrap();
        assert!(has_opcode(&spv_rank1, OP_IMAGE_QUERY_SIZE_LOD));
    }

    #[test]
    fn emit_io_dynamic_aoffi_gather_and_fetch_ms_emission() {
        let mut budget = IrPassBudget::new(256);
        let cfg_norm = TranslateConfig::default();
        // 3. Runtime AOFFI on SampleTex shifts the coordinates by offset / textureSize; on GatherTex requires supports_image_gather_extended.
        let mut sample_dyn = IrProgram::new(ShaderStage::Fragment);
        let blk_dyn = sample_dyn.new_block();
        let f05 = sample_dyn.emit(
            blk_dyn,
            Some(IrType::F32),
            Inst::ConstF32(0.5_f32.to_bits()),
        );
        let dyn_x = sample_dyn.emit(
            blk_dyn,
            Some(IrType::U32),
            Inst::LoadCbuf {
                binding: 0,
                byte_offset: 0,
            },
        );
        let dyn_y = sample_dyn.emit(
            blk_dyn,
            Some(IrType::U32),
            Inst::LoadCbuf {
                binding: 0,
                byte_offset: 4,
            },
        );
        sample_dyn.emit(
            blk_dyn,
            Some(IrType::Vec4F32),
            Inst::SampleTex {
                cbuf_binding: None,
                cbuf_byte_offset: 0,
                heap_handle: None,
                target: TexTarget::Color2D,
                coords: [Some(f05), Some(f05), None, None],
                lod: TexLodMode::Implicit,
                dref: None,
                offset: [Some(dyn_x), Some(dyn_y), None],
            },
        );
        sample_dyn.emit(blk_dyn, None, Inst::Return);
        collect_resources(&mut sample_dyn, &mut budget).unwrap();
        let spv_dyn =
            emit_spirv_with_config(&sample_dyn, &cfg_norm.device_caps, &cfg_norm).unwrap();
        crate::validate_spirv_structure(&spv_dyn).unwrap();
        assert!(has_opcode(&spv_dyn, OP_IMAGE_QUERY_SIZE_LOD));

        let mut gather_dyn = IrProgram::new(ShaderStage::Fragment);
        let blk_gd = gather_dyn.new_block();
        let f05 = gather_dyn.emit(blk_gd, Some(IrType::F32), Inst::ConstF32(0.5_f32.to_bits()));
        let dyn_x = gather_dyn.emit(
            blk_gd,
            Some(IrType::U32),
            Inst::LoadCbuf {
                binding: 0,
                byte_offset: 0,
            },
        );
        let dyn_y = gather_dyn.emit(
            blk_gd,
            Some(IrType::U32),
            Inst::LoadCbuf {
                binding: 0,
                byte_offset: 4,
            },
        );
        gather_dyn.emit(
            blk_gd,
            Some(IrType::Vec4F32),
            Inst::GatherTex {
                cbuf_binding: None,
                cbuf_byte_offset: 0,
                heap_handle: None,
                target: TexTarget::Color2D,
                coords: [Some(f05), Some(f05), None, None],
                component: 2,
                dref: None,
                offset: [Some(dyn_x), Some(dyn_y), None],
            },
        );
        gather_dyn.emit(blk_gd, None, Inst::Return);
        collect_resources(&mut gather_dyn, &mut budget).unwrap();
        assert!(matches!(
            emit_spirv_with_config(&gather_dyn, &cfg_norm.device_caps, &cfg_norm),
            Err(ShaderError::UnsupportedFeature { .. })
        ));
        let mut cfg_ext = cfg_norm;
        cfg_ext.device_caps.supports_image_gather_extended = true;
        let spv_g = emit_spirv_with_config(&gather_dyn, &cfg_ext.device_caps, &cfg_ext).unwrap();
        let mut found_dyn_off = false;
        let mut gather_comp_id = 0u32;
        let mut const_u32_map = std::collections::BTreeMap::new();
        let mut pos_g = 5usize;
        while pos_g < spv_g.len() {
            let wc = (spv_g[pos_g] >> 16) as usize;
            let op = spv_g[pos_g] & 0xFFFF;
            if op == 43 && wc == 4 {
                const_u32_map.insert(spv_g[pos_g + 2], spv_g[pos_g + 3]);
            }
            if op == u32::from(OP_IMAGE_GATHER) && wc >= 8 {
                gather_comp_id = spv_g[pos_g + 5];
                if (spv_g[pos_g + 6] & IMAGE_OPERAND_OFFSET) != 0 {
                    found_dyn_off = true;
                }
            }
            pos_g += wc.max(1);
        }
        assert!(found_dyn_off);
        assert_eq!(const_u32_map.get(&gather_comp_id).copied(), Some(2));
    }

    #[test]
    fn emit_io_fetch_ms_and_array_aoffi() {
        let mut budget = IrPassBudget::new(256);
        let cfg_norm = TranslateConfig::default();
        // 4. A multisampled image is bound as the grid of its samples (`ms = 0`), and FetchTex with
        // AOFFI emits OpIAdd.
        let mut fetch_ms = IrProgram::new(ShaderStage::Fragment);
        let blk_fm = fetch_ms.new_block();
        let zero_u = fetch_ms.emit(blk_fm, Some(IrType::U32), Inst::ConstU32(0));
        let one_u = fetch_ms.emit(blk_fm, Some(IrType::U32), Inst::ConstU32(1));
        fetch_ms.emit(
            blk_fm,
            Some(IrType::Vec4F32),
            Inst::FetchTex {
                cbuf_binding: None,
                cbuf_byte_offset: 0,
                heap_handle: None,
                target: TexTarget::Color2DMs,
                coords: [Some(zero_u), Some(zero_u), None, None],
                lod: zero_u,
                sample_index: Some(zero_u),
                offset: [Some(one_u), Some(one_u), None],
            },
        );
        fetch_ms.emit(blk_fm, None, Inst::Return);
        collect_resources(&mut fetch_ms, &mut budget).unwrap();
        let spv_f = emit_spirv_with_config(&fetch_ms, &cfg_norm.device_caps, &cfg_norm).unwrap();
        assert!(has_opcode(&spv_f, OP_IADD));
        let mut sample_dims = Vec::new();
        let mut pos_f = 5usize;
        while pos_f < spv_f.len() {
            let wc = (spv_f[pos_f] >> 16) as usize;
            if (spv_f[pos_f] & 0xFFFF) == u32::from(OP_TYPE_IMAGE) && wc >= 7 {
                sample_dims.push(spv_f[pos_f + 6]);
            }
            pos_f += wc.max(1);
        }
        assert_eq!(sample_dims, [0]);

        // FetchTex on ColorArray2D with 3 offsets only adds AOFFI to the 2 spatial dims (OP_IADD count == 2).
        let mut fetch_arr = IrProgram::new(ShaderStage::Fragment);
        let arr_blk = fetch_arr.new_block();
        let zu = fetch_arr.emit(arr_blk, Some(IrType::U32), Inst::ConstU32(0));
        let ou = fetch_arr.emit(arr_blk, Some(IrType::U32), Inst::ConstU32(1));
        fetch_arr.emit(
            arr_blk,
            Some(IrType::Vec4F32),
            Inst::FetchTex {
                cbuf_binding: None,
                cbuf_byte_offset: 0,
                heap_handle: None,
                target: TexTarget::ColorArray2D,
                coords: [Some(zu), Some(zu), Some(zu), None],
                lod: zu,
                sample_index: None,
                offset: [Some(ou), Some(ou), Some(ou)],
            },
        );
        fetch_arr.emit(arr_blk, None, Inst::Return);
        collect_resources(&mut fetch_arr, &mut budget).unwrap();
        let spv_fa = emit_spirv_with_config(&fetch_arr, &cfg_norm.device_caps, &cfg_norm).unwrap();
        let mut iadd_cnt = 0usize;
        let mut pos_fa = 5usize;
        while pos_fa < spv_fa.len() {
            let wc = (spv_fa[pos_fa] >> 16) as usize;
            if (spv_fa[pos_fa] & 0xFFFF) == u32::from(OP_IADD) {
                iadd_cnt = iadd_cnt.saturating_add(1);
            }
            pos_fa += wc.max(1);
        }
        assert_eq!(iadd_cnt, 2);
    }

    /// The texel the shader fetches for `sample` of pixel (3, 5), folded from the emitted module.
    fn fetched_texel(grid: [u8; 2], sample: u32) -> [u32; 2] {
        use super::{BTreeMap, OP_COMPOSITE_CONSTRUCT, OP_IMAGE_FETCH, OP_SHIFT_LEFT_LOGICAL};
        use super::{OP_BITWISE_AND, OP_BITWISE_OR, OP_SHIFT_RIGHT_LOGICAL};
        const OP_CONSTANT: u32 = 43;
        let mut budget = IrPassBudget::new(256);
        let config = TranslateConfig {
            tex_sample_grid: grid,
            ..TranslateConfig::default()
        };
        let mut program = IrProgram::new(ShaderStage::Fragment);
        let block = program.new_block();
        let [x, y, sample, lod] = [3, 5, sample, 0]
            .map(|value| program.emit(block, Some(IrType::U32), Inst::ConstU32(value)));
        program.emit(
            block,
            Some(IrType::Vec4F32),
            Inst::FetchTex {
                cbuf_binding: None,
                cbuf_byte_offset: 0,
                heap_handle: None,
                target: TexTarget::Color2DMs,
                coords: [Some(x), Some(y), None, None],
                lod,
                sample_index: Some(sample),
                offset: [None; 3],
            },
        );
        program.emit(block, None, Inst::Return);
        collect_resources(&mut program, &mut budget).unwrap();
        let words = emit_spirv_with_config(&program, &config.device_caps, &config).unwrap();
        let mut values = BTreeMap::new();
        let mut vectors = BTreeMap::new();
        let mut left = &words[5..];
        while let [first, ..] = *left {
            let (instruction, rest) = left.split_at((first >> 16) as usize);
            left = rest;
            let op = first & 0xFFFF;
            let args = &instruction[1..];
            if op == OP_CONSTANT {
                values.insert(args[1], args[2]);
            } else if op == u32::from(OP_COMPOSITE_CONSTRUCT) {
                vectors.insert(args[1], args[2..].to_vec());
            } else if op == u32::from(OP_IMAGE_FETCH) {
                return [0, 1].map(|axis| values[&vectors[&args[3]][axis]]);
            } else if let [_, id, a, b] = *args
                && let (Some(&a), Some(&b)) = (values.get(&a), values.get(&b))
            {
                let folded = match u16::try_from(op).unwrap() {
                    OP_SHIFT_LEFT_LOGICAL => a << b,
                    OP_SHIFT_RIGHT_LOGICAL => a >> b,
                    OP_BITWISE_AND => a & b,
                    OP_BITWISE_OR => a | b,
                    _ => panic!("unexpected op {op}"),
                };
                values.insert(id, folded);
            }
        }
        panic!("no fetch");
    }

    #[test]
    fn size_of_a_multisampled_texture_is_in_pixels() {
        let shifts = |grid| {
            let mut budget = IrPassBudget::new(256);
            let config = TranslateConfig {
                tex_sample_grid: grid,
                ..TranslateConfig::default()
            };
            let mut program = IrProgram::new(ShaderStage::Fragment);
            let block = program.new_block();
            let lod = program.emit(block, Some(IrType::U32), Inst::ConstU32(0));
            program.emit(
                block,
                Some(IrType::Vec4F32),
                Inst::FetchTex {
                    cbuf_binding: None,
                    cbuf_byte_offset: 0,
                    heap_handle: None,
                    target: TexTarget::Color2DMs,
                    coords: [Some(lod), Some(lod), None, None],
                    lod,
                    sample_index: Some(lod),
                    offset: [None; 3],
                },
            );
            let fetch_only = program.clone();
            for component in [0, 1] {
                program.emit(
                    block,
                    Some(IrType::U32),
                    Inst::QueryTex2dSize {
                        cbuf_binding: None,
                        cbuf_byte_offset: 0,
                        heap_handle: None,
                        lod,
                        component,
                    },
                );
            }
            [fetch_only, program].map(|mut program| {
                program.emit(block, None, Inst::Return);
                collect_resources(&mut program, &mut budget).unwrap();
                let words = emit_spirv_with_config(&program, &config.device_caps, &config).unwrap();
                let op = u32::from(super::OP_SHIFT_RIGHT_LOGICAL);
                let mut at = 5;
                let mut count = 0;
                while at < words.len() {
                    count += usize::from(words[at] & 0xFFFF == op);
                    at += (words[at] >> 16) as usize;
                }
                count
            })
        };
        let [fetch, sized] = shifts([4, 2]);
        assert_eq!(sized, fetch + 2);
        let [fetch, sized] = shifts([2, 1]);
        assert_eq!(sized, fetch + 1);
        assert_eq!(shifts([1, 1]), [0, 0]);
    }

    #[test]
    fn each_sample_is_read_from_its_place_in_the_pixel() {
        // Mesa `nvc0_context.c`, the MS sample coordinate offsets of `NVC0_CB_AUX_MS_INFO`.
        let places = [
            [0, 0],
            [1, 0],
            [0, 1],
            [1, 1],
            [2, 0],
            [3, 0],
            [2, 1],
            [3, 1],
        ];
        for grid @ [across, down] in [[1, 1], [2, 1], [2, 2], [4, 2]] {
            for (sample, [right, below]) in (0..u32::from(across * down)).zip(places) {
                assert_eq!(
                    fetched_texel(grid, sample),
                    [3 * u32::from(across) + right, 5 * u32::from(down) + below],
                    "{grid:?} sample {sample}"
                );
            }
        }
    }

    #[test]
    fn w22c_b1_d3_ms_query_levels_gather_const_aoffi_range_and_txd_unnorm() {
        use crate::backend::spirv::ops::{OP_FDIV, OP_IMAGE_QUERY_LEVELS};

        let mut budget = IrPassBudget::new(256);
        let cfg_norm = TranslateConfig::default();

        // 1. [B1] QueryTex2dLevels on Color2DMs returns ConstU32(1) without OpImageQueryLevels.
        let mut p_ms = IrProgram::new(ShaderStage::Fragment);
        let blk = p_ms.new_block();
        let z = p_ms.emit(blk, Some(IrType::U32), Inst::ConstU32(0));
        p_ms.emit(
            blk,
            Some(IrType::Vec4F32),
            Inst::FetchTex {
                cbuf_binding: None,
                cbuf_byte_offset: 0,
                heap_handle: None,
                target: TexTarget::Color2DMs,
                coords: [Some(z), Some(z), None, None],
                lod: z,
                sample_index: Some(z),
                offset: [None; 3],
            },
        );
        p_ms.emit(
            blk,
            Some(IrType::U32),
            Inst::QueryTex2dLevels {
                cbuf_binding: None,
                cbuf_byte_offset: 0,
                heap_handle: None,
            },
        );
        p_ms.emit(blk, None, Inst::Return);
        collect_resources(&mut p_ms, &mut budget).unwrap();
        let spv_ms = emit_spirv_with_config(&p_ms, &cfg_norm.device_caps, &cfg_norm).unwrap();
        assert!(!has_opcode(&spv_ms, OP_IMAGE_QUERY_LEVELS));

        // 2. [B1] GatherTex const AOFFI in [-8, 7] succeeds without shaderImageGatherExtended;
        //    outside [-8, 7] (-9 or +8) fails closed without cap and enables CAP_IMAGE_GATHER_EXTENDED (25) with cap.
        let mut run_gather_const = |ox_val: i32, oy_val: i32, ext: bool| {
            let mut p = IrProgram::new(ShaderStage::Fragment);
            let b = p.new_block();
            let f05 = p.emit(b, Some(IrType::F32), Inst::ConstF32(0.5_f32.to_bits()));
            let ox = p.emit(b, Some(IrType::U32), Inst::ConstU32(ox_val.cast_unsigned()));
            let oy = p.emit(b, Some(IrType::U32), Inst::ConstU32(oy_val.cast_unsigned()));
            p.emit(
                b,
                Some(IrType::Vec4F32),
                Inst::GatherTex {
                    cbuf_binding: None,
                    cbuf_byte_offset: 0,
                    heap_handle: None,
                    target: TexTarget::Color2D,
                    coords: [Some(f05), Some(f05), None, None],
                    component: 0,
                    dref: None,
                    offset: [Some(ox), Some(oy), None],
                },
            );
            p.emit(b, None, Inst::Return);
            collect_resources(&mut p, &mut budget).unwrap();
            let mut cfg = cfg_norm.clone();
            cfg.device_caps.supports_image_gather_extended = ext;
            emit_spirv_with_config(&p, &cfg.device_caps, &cfg)
        };
        assert!(run_gather_const(-8, 7, false).is_ok());
        assert!(matches!(
            run_gather_const(-9, 0, false),
            Err(ShaderError::UnsupportedFeature { .. })
        ));
        assert!(matches!(
            run_gather_const(0, 8, false),
            Err(ShaderError::UnsupportedFeature { .. })
        ));
        let spv_ext = run_gather_const(-9, 8, true).unwrap();
        assert!(
            spv_ext
                .windows(2)
                .any(|w| w[0] == ((2 << 16) | 0x0011) && w[1] == 25)
        );

        // 3. [D3] SampleTexGrad (TXD) with unnormalized_tex_mask=1 divides coords + ddx + ddy by textureSize (6 OP_FDIV for 2D).
        let mut p_txd = IrProgram::new(ShaderStage::Fragment);
        let b = p_txd.new_block();
        let f05 = p_txd.emit(b, Some(IrType::F32), Inst::ConstF32(0.5_f32.to_bits()));
        let f01 = p_txd.emit(b, Some(IrType::F32), Inst::ConstF32(0.1_f32.to_bits()));
        p_txd.emit(
            b,
            Some(IrType::Vec4F32),
            Inst::SampleTexGrad {
                cbuf_binding: None,
                cbuf_byte_offset: 0,
                heap_handle: None,
                target: TexTarget::Color2D,
                coords: [Some(f05), Some(f05), None, None],
                ddx: [Some(f01), Some(f01), None],
                ddy: [Some(f01), Some(f01), None],
                offset: [None; 3],
            },
        );
        p_txd.emit(b, None, Inst::Return);
        collect_resources(&mut p_txd, &mut budget).unwrap();
        let spv_txd_norm =
            emit_spirv_with_config(&p_txd, &cfg_norm.device_caps, &cfg_norm).unwrap();
        assert!(!has_opcode(&spv_txd_norm, OP_FDIV));
        let mut cfg_un = cfg_norm;
        cfg_un.unnormalized_tex_mask = 1;
        let spv_txd = emit_spirv_with_config(&p_txd, &cfg_un.device_caps, &cfg_un).unwrap();
        let mut fdiv_cnt = 0usize;
        let mut pos = 5usize;
        while pos < spv_txd.len() {
            let wc = (spv_txd[pos] >> 16) as usize;
            if (spv_txd[pos] & 0xFFFF) == u32::from(OP_FDIV) {
                fdiv_cnt = fdiv_cnt.saturating_add(1);
            }
            pos += wc.max(1);
        }
        assert_eq!(fdiv_cnt, 6);
    }

    #[test]
    fn w23b_clip_distance_bounds_and_isolated_layer_builtins() {
        use super::{input_var_key, output_var_key};
        use crate::backend::spirv::ops::{
            BUILTIN_LAYER, BUILTIN_VIEWPORT_INDEX, CAP_CLIP_DISTANCE, CAP_GEOMETRY, DEC_BUILT_IN,
            OP_CAPABILITY, OP_DECORATE,
        };
        use crate::contract::DeviceCaps;
        use crate::ir::AttrId;

        fn has_builtin(words: &[u32], builtin: u32) -> bool {
            let mut pos = 5usize;
            while pos < words.len() {
                let wc = (words[pos] >> 16) as usize;
                let op = (words[pos] & 0xFFFF) as u16;
                if op == OP_DECORATE
                    && wc >= 4
                    && words[pos.saturating_add(2)] == DEC_BUILT_IN
                    && words[pos.saturating_add(3)] == builtin
                {
                    return true;
                }
                pos = pos.saturating_add(wc.max(1));
            }
            false
        }

        // Kills emit_io.rs:34,52 (ClipDistance(c) if c < 8).
        assert!(input_var_key(ShaderStage::Fragment, AttrId::ClipDistance(7)).is_some());
        assert!(input_var_key(ShaderStage::Fragment, AttrId::ClipDistance(8)).is_none());
        assert!(output_var_key(ShaderStage::Vertex, AttrId::ClipDistance(7)).is_some());
        assert!(output_var_key(ShaderStage::Vertex, AttrId::ClipDistance(8)).is_none());

        // Isolated FS InputLayer (kills emit.rs:638 == vs !=).
        let mut fs_layer = IrProgram::new(ShaderStage::Fragment);
        let b = fs_layer.new_block();
        let _ = fs_layer.emit(
            b,
            Some(IrType::U32),
            Inst::LoadAttr {
                attr: AttrId::Layer,
            },
        );
        fs_layer.emit(b, None, Inst::Return);
        let mut budget = IrPassBudget::new(1024);
        collect_resources(&mut fs_layer, &mut budget).unwrap();
        assert!(
            emit_spirv_with_config(
                &fs_layer,
                &DeviceCaps::default(),
                &TranslateConfig::default(),
            )
            .is_err()
        );
        let geom_caps = DeviceCaps {
            supports_geometry_shader: true,
            ..DeviceCaps::default()
        };
        let frag_spv =
            emit_spirv_with_config(&fs_layer, &geom_caps, &TranslateConfig::default()).unwrap();
        assert!(has_builtin(&frag_spv, BUILTIN_LAYER));
        assert!(!has_builtin(&frag_spv, BUILTIN_VIEWPORT_INDEX));
        let mut has_cap_geometry = false;
        let mut pos = 5usize;
        while pos < frag_spv.len() {
            let wc = (frag_spv[pos] >> 16) as usize;
            if (frag_spv[pos] & 0xFFFF) as u16 == OP_CAPABILITY
                && wc >= 2
                && frag_spv[pos.saturating_add(1)] == CAP_GEOMETRY
            {
                has_cap_geometry = true;
            }
            pos = pos.saturating_add(wc.max(1));
        }
        assert!(has_cap_geometry);

        // Isolated VS OutputLayer (kills emit.rs:667 == vs !=).
        let mut vs_layer = IrProgram::new(ShaderStage::Vertex);
        let b = vs_layer.new_block();
        let z = vs_layer.emit(b, Some(IrType::U32), Inst::ConstU32(0));
        vs_layer.emit(
            b,
            None,
            Inst::StoreAttr {
                attr: AttrId::Layer,
                value: z,
            },
        );
        vs_layer.emit(b, None, Inst::Return);
        collect_resources(&mut vs_layer, &mut budget).unwrap();
        let mut cfg_vs = TranslateConfig::default();
        cfg_vs.device_caps.supports_shader_viewport_index_layer = true;
        let vert_spv = emit_spirv_with_config(&vs_layer, &cfg_vs.device_caps, &cfg_vs).unwrap();
        assert!(has_builtin(&vert_spv, BUILTIN_LAYER));
        assert!(!has_builtin(&vert_spv, BUILTIN_VIEWPORT_INDEX));

        // ClipDistance emits OpCapability ClipDistance (kills types.rs:32 << -> >>).
        let mut vs_clip = IrProgram::new(ShaderStage::Vertex);
        let b = vs_clip.new_block();
        let f = vs_clip.emit(b, Some(IrType::F32), Inst::ConstF32(0));
        vs_clip.emit(
            b,
            None,
            Inst::StoreAttr {
                attr: AttrId::ClipDistance(0),
                value: f,
            },
        );
        vs_clip.emit(b, None, Inst::Return);
        collect_resources(&mut vs_clip, &mut budget).unwrap();
        assert!(
            emit_spirv_with_config(
                &vs_clip,
                &DeviceCaps::default(),
                &TranslateConfig::default(),
            )
            .is_err()
        );
        let clip_caps = DeviceCaps {
            supports_shader_clip_distance: true,
            ..DeviceCaps::default()
        };
        let clip_spv =
            emit_spirv_with_config(&vs_clip, &clip_caps, &TranslateConfig::default()).unwrap();
        let mut has_cap_clip = false;
        let mut cpos = 5usize;
        while cpos < clip_spv.len() {
            let wc = (clip_spv[cpos] >> 16) as usize;
            if (clip_spv[cpos] & 0xFFFF) as u16 == OP_CAPABILITY
                && wc >= 2
                && clip_spv[cpos.saturating_add(1)] == CAP_CLIP_DISTANCE
            {
                has_cap_clip = true;
            }
            cpos = cpos.saturating_add(wc.max(1));
        }
        assert!(has_cap_clip);
    }

    #[test]
    fn w24b_isolated_viewport_masks_wave32_vs_wave64_and_gs_point_size() {
        use crate::backend::spirv::ops::{
            BUILTIN_PRIMITIVE_ID, BUILTIN_SUBGROUP_EQ_MASK, BUILTIN_SUBGROUP_GE_MASK,
            BUILTIN_SUBGROUP_GT_MASK, BUILTIN_SUBGROUP_LE_MASK, BUILTIN_SUBGROUP_LT_MASK,
            BUILTIN_VIEWPORT_INDEX, DEC_BUILT_IN, OP_DECORATE, OP_GROUP_NON_UNIFORM_ALL, OP_SELECT,
        };
        use crate::contract::DeviceCaps;
        use crate::ir::{AttrId, SysVal, VoteOp};

        fn has_builtin(words: &[u32], builtin: u32) -> bool {
            let mut pos = 5usize;
            while pos < words.len() {
                let wc = (words[pos] >> 16) as usize;
                let op = (words[pos] & 0xFFFF) as u16;
                if op == OP_DECORATE
                    && wc >= 4
                    && words[pos.saturating_add(2)] == DEC_BUILT_IN
                    && words[pos.saturating_add(3)] == builtin
                {
                    return true;
                }
                pos = pos.saturating_add(wc.max(1));
            }
            false
        }
        fn has_op(words: &[u32], target: u16) -> bool {
            let mut pos = 5usize;
            while pos < words.len() {
                let wc = (words[pos] >> 16) as usize;
                if (words[pos] & 0xFFFF) as u16 == target {
                    return true;
                }
                pos = pos.saturating_add(wc.max(1));
            }
            false
        }

        let mut budget = IrPassBudget::new(1024);
        let cfg32 = TranslateConfig::default();
        let cfg64 = TranslateConfig {
            device_caps: DeviceCaps {
                subgroup_size: 64,
                ..DeviceCaps::default()
            },
            ..TranslateConfig::default()
        };

        // Isolated FS InputViewportIndex (kills emit.rs:708).
        let mut fs_vp = IrProgram::new(ShaderStage::Fragment);
        let b = fs_vp.new_block();
        fs_vp.emit(
            b,
            Some(IrType::U32),
            Inst::LoadAttr {
                attr: AttrId::ViewportIndex,
            },
        );
        fs_vp.emit(b, None, Inst::Return);
        collect_resources(&mut fs_vp, &mut budget).unwrap();
        let cfg_mvp = TranslateConfig {
            device_caps: DeviceCaps {
                supports_multi_viewport: true,
                ..DeviceCaps::default()
            },
            ..TranslateConfig::default()
        };
        let vp_spv = emit_spirv_with_config(&fs_vp, &cfg_mvp.device_caps, &cfg_mvp).unwrap();
        assert!(has_builtin(&vp_spv, BUILTIN_VIEWPORT_INDEX));
        assert!(!has_builtin(&vp_spv, BUILTIN_PRIMITIVE_ID));

        // Isolated S2R Subgroup*Mask (kills emit_io.rs:570-573 + emit_io.rs:502 Wave32 vs Wave64).
        for (sv, expected_bi) in [
            (SysVal::SubgroupEqMask, BUILTIN_SUBGROUP_EQ_MASK),
            (SysVal::SubgroupLtMask, BUILTIN_SUBGROUP_LT_MASK),
            (SysVal::SubgroupLeMask, BUILTIN_SUBGROUP_LE_MASK),
            (SysVal::SubgroupGtMask, BUILTIN_SUBGROUP_GT_MASK),
            (SysVal::SubgroupGeMask, BUILTIN_SUBGROUP_GE_MASK),
        ] {
            let mut p = IrProgram::new(ShaderStage::Fragment);
            let bb = p.new_block();
            p.emit(bb, Some(IrType::U32), Inst::LoadSysVal(sv));
            p.emit(bb, None, Inst::Return);
            collect_resources(&mut p, &mut budget).unwrap();
            let s32 = emit_spirv_with_config(&p, &cfg32.device_caps, &cfg32).unwrap();
            let s64 = emit_spirv_with_config(&p, &cfg64.device_caps, &cfg64).unwrap();
            assert!(has_builtin(&s32, expected_bi));
            assert!(!has_op(&s32, OP_SELECT));
            assert!(has_op(&s64, OP_SELECT));
        }

        // Wave32 vs Wave64 VOTE.ALL (kills emit_alu.rs:300).
        let mut p_vote = IrProgram::new(ShaderStage::Fragment);
        let bv = p_vote.new_block();
        let t = p_vote.emit(bv, Some(IrType::U1), Inst::ConstBool(true));
        p_vote.emit(
            bv,
            Some(IrType::U1),
            Inst::SubgroupVote {
                op: VoteOp::All,
                pred: t,
            },
        );
        p_vote.emit(bv, None, Inst::Return);
        collect_resources(&mut p_vote, &mut budget).unwrap();
        let v32 = emit_spirv_with_config(&p_vote, &cfg32.device_caps, &cfg32).unwrap();
        let v64 = emit_spirv_with_config(&p_vote, &cfg64.device_caps, &cfg64).unwrap();
        assert!(has_op(&v32, OP_GROUP_NON_UNIFORM_ALL));
        assert!(!has_op(&v64, OP_GROUP_NON_UNIFORM_ALL));
    }

    #[test]
    fn w24b_gs_triangles_array_len_emit_end_and_point_size() {
        use crate::backend::spirv::ops::{
            BUILTIN_POINT_SIZE, DEC_BUILT_IN, DEC_FLAT, OP_CONSTANT, OP_DECORATE, OP_EMIT_VERTEX,
            OP_END_PRIMITIVE, OP_STORE, OP_TYPE_ARRAY,
        };
        use crate::contract::{GeometryInputTopology, GeometryOutputTopology};
        use crate::ir::{AttrId, GeometryInfo};

        fn has_builtin(words: &[u32], builtin: u32) -> bool {
            let mut pos = 5usize;
            while pos < words.len() {
                let wc = (words[pos] >> 16) as usize;
                let op = (words[pos] & 0xFFFF) as u16;
                if op == OP_DECORATE
                    && wc >= 4
                    && words[pos.saturating_add(2)] == DEC_BUILT_IN
                    && words[pos.saturating_add(3)] == builtin
                {
                    return true;
                }
                pos = pos.saturating_add(wc.max(1));
            }
            false
        }
        fn has_op(words: &[u32], target: u16) -> bool {
            let mut pos = 5usize;
            while pos < words.len() {
                let wc = (words[pos] >> 16) as usize;
                if (words[pos] & 0xFFFF) as u16 == target {
                    return true;
                }
                pos = pos.saturating_add(wc.max(1));
            }
            false
        }

        let mut budget = IrPassBudget::new(1024);
        let cfg32 = TranslateConfig::default();

        // GS OpTypeArray length == 3 for Triangles, OpEmitVertex/OpEndPrimitive present,
        // and OutputPointSize NOT skipped in GS even when fixed_state_point_size is Some.
        let mut gs = IrProgram::new(ShaderStage::Geometry);
        gs.geometry = Some(GeometryInfo {
            input_topology: GeometryInputTopology::Triangles,
            output_topology: GeometryOutputTopology::TriangleStrip,
            max_output_vertices: 3,
            invocations: 1,
        });
        let bg = gs.new_block();
        let z = gs.emit(bg, Some(IrType::U32), Inst::ConstU32(0));
        let f = gs.emit(bg, Some(IrType::F32), Inst::ConstF32(1.0_f32.to_bits()));
        gs.emit(
            bg,
            Some(IrType::U32),
            Inst::LoadAttr {
                attr: AttrId::PrimitiveId,
            },
        );
        gs.emit(
            bg,
            Some(IrType::F32),
            Inst::LoadAttrVertex {
                attr: AttrId::Position(0),
                vertex: z,
            },
        );
        gs.emit(
            bg,
            None,
            Inst::StoreAttr {
                attr: AttrId::PointSize,
                value: f,
            },
        );
        gs.emit(bg, None, Inst::EmitVertex);
        gs.emit(bg, None, Inst::EndPrimitive);
        gs.emit(bg, None, Inst::Return);
        collect_resources(&mut gs, &mut budget).unwrap();
        let cfg_fps = TranslateConfig {
            device_caps: crate::contract::DeviceCaps {
                supports_geometry_shader: true,
                ..crate::contract::DeviceCaps::default()
            },
            fixed_state_point_size: Some(2.0_f32.to_bits()),
            ..TranslateConfig::default()
        };
        assert!(emit_spirv_with_config(&gs, &cfg32.device_caps, &cfg32).is_err());
        let gs_spv = emit_spirv_with_config(&gs, &cfg_fps.device_caps, &cfg_fps).unwrap();
        assert!(has_op(&gs_spv, OP_EMIT_VERTEX));
        assert!(has_op(&gs_spv, OP_END_PRIMITIVE));
        assert!(has_builtin(&gs_spv, BUILTIN_POINT_SIZE));
        assert!(has_op(&gs_spv, OP_STORE));
        // GS InputPrimitiveId must NOT be decorated with Flat (only FS inputs get Flat).
        let mut has_flat = false;
        let mut fpos = 5usize;
        while fpos < gs_spv.len() {
            let wc = (gs_spv[fpos] >> 16) as usize;
            if (gs_spv[fpos] & 0xFFFF) as u16 == OP_DECORATE
                && wc >= 3
                && gs_spv[fpos.saturating_add(2)] == DEC_FLAT
            {
                has_flat = true;
            }
            fpos = fpos.saturating_add(wc.max(1));
        }
        assert!(!has_flat);
        // Verify OpTypeArray length constant for Triangles is 3 (not 1).
        let mut const3_id = None;
        let mut has_arr_len3 = false;
        let mut pos = 5usize;
        while pos < gs_spv.len() {
            let wc = (gs_spv[pos] >> 16) as usize;
            let op = (gs_spv[pos] & 0xFFFF) as u16;
            if op == OP_CONSTANT && wc == 4 && gs_spv[pos.saturating_add(3)] == 3 {
                const3_id = Some(gs_spv[pos.saturating_add(2)]);
            }
            if op == OP_TYPE_ARRAY && wc == 4 && Some(gs_spv[pos.saturating_add(3)]) == const3_id {
                has_arr_len3 = true;
            }
            pos = pos.saturating_add(wc.max(1));
        }
        assert!(has_arr_len3);

        // Vertex shader OutputPointSize with fixed_state_point_size == None still stores PointSize.
        let mut vs_ps = IrProgram::new(ShaderStage::Vertex);
        let bvs = vs_ps.new_block();
        let fv = vs_ps.emit(bvs, Some(IrType::F32), Inst::ConstF32(1.0_f32.to_bits()));
        vs_ps.emit(
            bvs,
            None,
            Inst::StoreAttr {
                attr: AttrId::PointSize,
                value: fv,
            },
        );
        vs_ps.emit(bvs, None, Inst::Return);
        collect_resources(&mut vs_ps, &mut budget).unwrap();
        let vertex_spv = emit_spirv_with_config(&vs_ps, &cfg32.device_caps, &cfg32).unwrap();
        assert!(has_op(&vertex_spv, OP_STORE));
    }

    #[test]
    fn w25b_tess_var_keys_execution_modes_clip_bounds_and_store_attr_vertex() {
        use super::{input_var_key, output_var_key};
        use crate::backend::spirv::ops::{
            BUILTIN_CLIP_DISTANCE, EXEC_MODE_OUTPUT_VERTICES, EXEC_MODE_TRIANGLES, OP_CONSTANT,
            OP_DECORATE, OP_EXECUTION_MODE, OP_STORE, OP_TYPE_ARRAY,
        };
        use crate::contract::{
            DeviceCaps, TessellationDomain, TessellationSpacing, TessellationWinding,
        };
        use crate::ir::{AttrId, TessControlInfo, TessEvalInfo};

        // Exact component bounds for tessellation input/output var keys.
        assert!(input_var_key(ShaderStage::TessEval, AttrId::TessCoord(2)).is_some());
        assert!(input_var_key(ShaderStage::TessEval, AttrId::TessCoord(3)).is_none());
        assert!(input_var_key(ShaderStage::TessEval, AttrId::TessLevelOuter(3)).is_some());
        assert!(input_var_key(ShaderStage::TessEval, AttrId::TessLevelOuter(4)).is_none());
        assert!(input_var_key(ShaderStage::TessEval, AttrId::TessLevelInner(1)).is_some());
        assert!(input_var_key(ShaderStage::TessEval, AttrId::TessLevelInner(2)).is_none());
        assert!(input_var_key(ShaderStage::TessEval, AttrId::PatchGeneric(0, 3)).is_some());
        assert!(input_var_key(ShaderStage::TessEval, AttrId::PatchGeneric(0, 4)).is_none());

        assert!(output_var_key(ShaderStage::TessControl, AttrId::TessLevelOuter(3)).is_some());
        assert!(output_var_key(ShaderStage::TessControl, AttrId::TessLevelOuter(4)).is_none());
        assert!(output_var_key(ShaderStage::TessControl, AttrId::TessLevelInner(1)).is_some());
        assert!(output_var_key(ShaderStage::TessControl, AttrId::TessLevelInner(2)).is_none());
        assert!(output_var_key(ShaderStage::TessControl, AttrId::PatchGeneric(0, 3)).is_some());
        assert!(output_var_key(ShaderStage::TessControl, AttrId::PatchGeneric(0, 4)).is_none());

        let has_exec_mode = |words: &[u32], mode: u32| -> bool {
            let mut pos = 5usize;
            while pos < words.len() {
                let wc = (words[pos] >> 16) as usize;
                if (words[pos] & 0xFFFF) as u16 == OP_EXECUTION_MODE
                    && wc >= 3
                    && words[pos.saturating_add(2)] == mode
                {
                    return true;
                }
                pos = pos.saturating_add(wc.max(1));
            }
            false
        };
        let has_arr_len = |words: &[u32], target_len: u32| -> bool {
            let mut cid = None;
            let mut pos = 5usize;
            while pos < words.len() {
                let wc = (words[pos] >> 16) as usize;
                let op = (words[pos] & 0xFFFF) as u16;
                if op == OP_CONSTANT && wc == 4 && words[pos.saturating_add(3)] == target_len {
                    cid = Some(words[pos.saturating_add(2)]);
                }
                if op == OP_TYPE_ARRAY && wc == 4 && Some(words[pos.saturating_add(3)]) == cid {
                    return true;
                }
                pos = pos.saturating_add(wc.max(1));
            }
            false
        };

        let mut budget = IrPassBudget::new(1024);
        let tess_caps = DeviceCaps {
            supports_tessellation_shader: true,
            supports_shader_clip_distance: true,
            ..DeviceCaps::default()
        };
        let tess_cfg = TranslateConfig {
            device_caps: tess_caps,
            ..TranslateConfig::default()
        };

        // 1. TCS with output_vertices == 3: OpTypeArray len == 3, OP_STORE emitted, OutputVertices exec mode.
        let mut tcs = IrProgram::new(ShaderStage::TessControl);
        tcs.tess_control = Some(TessControlInfo { output_vertices: 3 });
        let bt = tcs.new_block();
        let v0 = tcs.emit(bt, Some(IrType::U32), Inst::ConstU32(0));
        let f1 = tcs.emit(bt, Some(IrType::F32), Inst::ConstF32(1.0_f32.to_bits()));
        tcs.emit(
            bt,
            None,
            Inst::StoreAttrVertex {
                attr: AttrId::Position(0),
                vertex: v0,
                value: f1,
            },
        );
        tcs.emit(bt, None, Inst::Return);
        collect_resources(&mut tcs, &mut budget).unwrap();
        let tcs_spv = emit_spirv_with_config(&tcs, &tess_caps, &tess_cfg).unwrap();
        assert!(has_arr_len(&tcs_spv, 3));
        assert!(has_opcode(&tcs_spv, OP_STORE));
        assert!(has_exec_mode(&tcs_spv, EXEC_MODE_OUTPUT_VERTICES));

        // 2. TES direct metadata validation + Triangles execution mode.
        let mut tes = IrProgram::new(ShaderStage::TessEval);
        let be = tes.new_block();
        tes.emit(be, None, Inst::Return);
        // Missing caps -> UnsupportedFeature; missing tess_eval metadata -> InvalidSpirv.
        assert!(matches!(
            emit_spirv_with_config(&tes, &DeviceCaps::default(), &TranslateConfig::default()),
            Err(ShaderError::UnsupportedFeature { .. })
        ));
        assert!(matches!(
            emit_spirv_with_config(&tes, &tess_caps, &tess_cfg),
            Err(ShaderError::InvalidSpirv { .. })
        ));
        tes.tess_eval = Some(TessEvalInfo {
            domain: TessellationDomain::Triangles,
            spacing: TessellationSpacing::Equal,
            winding: TessellationWinding::Ccw,
            point_mode: false,
        });
        let eval_spv = emit_spirv_with_config(&tes, &tess_caps, &tess_cfg).unwrap();
        assert!(has_exec_mode(&eval_spv, EXEC_MODE_TRIANGLES));

        // 3. Fragment shader with user_clip_enable = 0x01:
        //    - does NOT declare ClipDistance when not read;
        //    - when InputClipDistance IS read, its array length remains 8 (not 1).
        let mut fs_no_clip = IrProgram::new(ShaderStage::Fragment);
        let bf0 = fs_no_clip.new_block();
        fs_no_clip.emit(bf0, None, Inst::Return);
        let clip_cfg = TranslateConfig {
            device_caps: tess_caps,
            user_clip_enable: 0x01,
            ..TranslateConfig::default()
        };
        let fs0_spv = emit_spirv_with_config(&fs_no_clip, &tess_caps, &clip_cfg).unwrap();
        let mut has_clip_builtin = false;
        let mut pos = 5usize;
        while pos < fs0_spv.len() {
            let wc = (fs0_spv[pos] >> 16) as usize;
            if (fs0_spv[pos] & 0xFFFF) as u16 == OP_DECORATE
                && wc >= 4
                && fs0_spv[pos.saturating_add(3)] == BUILTIN_CLIP_DISTANCE
            {
                has_clip_builtin = true;
            }
            pos = pos.saturating_add(wc.max(1));
        }
        assert!(!has_clip_builtin);

        let mut fs_in_clip = IrProgram::new(ShaderStage::Fragment);
        let bf1 = fs_in_clip.new_block();
        fs_in_clip.emit(
            bf1,
            Some(IrType::F32),
            Inst::LoadAttr {
                attr: AttrId::ClipDistance(0),
            },
        );
        fs_in_clip.emit(bf1, None, Inst::Return);
        collect_resources(&mut fs_in_clip, &mut budget).unwrap();
        let fs1_spv = emit_spirv_with_config(&fs_in_clip, &tess_caps, &clip_cfg).unwrap();
        assert!(has_arr_len(&fs1_spv, 8));
        assert!(!has_arr_len(&fs1_spv, 1));
    }

    #[test]
    fn w25b_laneid_wave64_mask_and_load_attr_vertex_clamp() {
        use crate::backend::spirv::ops::{
            BUILTIN_INVOCATION_ID, DEC_BUILT_IN, OP_ACCESS_CHAIN, OP_BITWISE_AND, OP_CONSTANT,
            OP_DECORATE, OP_EXT_INST, OP_LOAD,
        };
        use crate::contract::DeviceCaps;
        use crate::ir::{AttrId, SysVal, TessControlInfo};

        let mut budget = IrPassBudget::new(1024);

        // 580152dd [D1]: SR_LANEID masked with & 31 iff subgroup_size > 32.
        let mut lane_prog = IrProgram::new(ShaderStage::Fragment);
        let bl = lane_prog.new_block();
        let lane = lane_prog.emit(
            bl,
            Some(IrType::U32),
            Inst::LoadSysVal(SysVal::SubgroupLocalInvocationId),
        );
        let lane_f = lane_prog.emit(bl, Some(IrType::F32), Inst::BitcastU32ToF32(lane));
        lane_prog.emit(
            bl,
            None,
            Inst::StoreAttr {
                attr: AttrId::ColorTarget(0, 0),
                value: lane_f,
            },
        );
        lane_prog.emit(bl, None, Inst::Return);
        collect_resources(&mut lane_prog, &mut budget).unwrap();
        let caps32 = DeviceCaps {
            subgroup_size: 32,
            ..DeviceCaps::default()
        };
        let caps64 = DeviceCaps {
            subgroup_size: 64,
            ..DeviceCaps::default()
        };
        // Raw IR SysVal::SubgroupLocalInvocationId stays unmasked on Wave64 so SHFL partition math
        // (`raw & !31`) preserves warp_base; Maxwell S2R SR_LANEID masking lives in `lower_s2r`.
        let spv32 =
            emit_spirv_with_config(&lane_prog, &caps32, &TranslateConfig::default()).unwrap();
        let spv64 =
            emit_spirv_with_config(&lane_prog, &caps64, &TranslateConfig::default()).unwrap();
        assert!(!has_opcode(&spv32, OP_BITWISE_AND));
        assert!(!has_opcode(&spv64, OP_BITWISE_AND));

        // #298 [D6]: LoadAttrVertex clamps dynamic vertex index via GLSL UMin(v, vertex_count - 1).
        let tess_caps = DeviceCaps {
            supports_tessellation_shader: true,
            ..DeviceCaps::default()
        };
        let tess_cfg = TranslateConfig {
            device_caps: tess_caps,
            ..TranslateConfig::default()
        };
        let mut tcs_load = IrProgram::new(ShaderStage::TessControl);
        tcs_load.tess_control = Some(TessControlInfo { output_vertices: 3 });
        let btl = tcs_load.new_block();
        let v_dyn = tcs_load.emit(btl, Some(IrType::U32), Inst::ConstU32(99));
        let loaded = tcs_load.emit(
            btl,
            Some(IrType::F32),
            Inst::LoadAttrVertex {
                attr: AttrId::Position(0),
                vertex: v_dyn,
            },
        );
        tcs_load.emit(
            btl,
            None,
            Inst::StoreAttrVertex {
                attr: AttrId::Position(0),
                vertex: v_dyn,
                value: loaded,
            },
        );
        tcs_load.emit(btl, None, Inst::Return);
        collect_resources(&mut tcs_load, &mut budget).unwrap();
        let tcs_load_spv = emit_spirv_with_config(&tcs_load, &tess_caps, &tess_cfg).unwrap();
        assert!(has_opcode(&tcs_load_spv, OP_EXT_INST));
        let mut has_const_31 = false;
        let mut inv_var_id = None;
        let mut inv_loaded_id = None;
        let mut store_chain_uses_inv = false;
        let mut p = 5usize;
        while p < tcs_load_spv.len() {
            let wc = (tcs_load_spv[p] >> 16) as usize;
            let op = (tcs_load_spv[p] & 0xFFFF) as u16;
            if op == OP_CONSTANT && wc == 4 && tcs_load_spv[p.saturating_add(3)] == 31 {
                has_const_31 = true;
            }
            if op == OP_DECORATE
                && wc == 4
                && tcs_load_spv[p.saturating_add(2)] == DEC_BUILT_IN
                && tcs_load_spv[p.saturating_add(3)] == BUILTIN_INVOCATION_ID
            {
                inv_var_id = Some(tcs_load_spv[p.saturating_add(1)]);
            }
            if op == OP_LOAD && wc >= 4 && inv_var_id == Some(tcs_load_spv[p.saturating_add(3)]) {
                inv_loaded_id = Some(tcs_load_spv[p.saturating_add(2)]);
            }
            if op == OP_ACCESS_CHAIN
                && wc >= 5
                && inv_loaded_id == Some(tcs_load_spv[p.saturating_add(4)])
            {
                store_chain_uses_inv = true;
            }
            p = p.saturating_add(wc.max(1));
        }
        assert!(has_const_31);
        assert!(
            store_chain_uses_inv,
            "TCS StoreAttrVertex must index output array by BuiltIn InvocationId (#304 [D5])"
        );
    }
}
