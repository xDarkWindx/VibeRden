//! SPIR-V 1.3 I/O, epilogue, terminator, dynamic cbuf, sysval, texture, and UNORM24 depth emission.

use std::collections::BTreeMap;

use crate::backend::spirv::emit::{SpirvBuilder, VarKey};
use crate::backend::spirv::emit_alu::lookup_val;
use crate::backend::spirv::ops::{
    DEC_NO_CONTRACTION, GLSL_FMAX, GLSL_FMIN, GLSL_ROUND_EVEN, GLSL_UMIN, IMAGE_OPERAND_GRAD,
    IMAGE_OPERAND_LOD, OP_ACCESS_CHAIN, OP_BITCAST, OP_BITWISE_AND, OP_BRANCH,
    OP_BRANCH_CONDITIONAL, OP_COMPOSITE_CONSTRUCT, OP_COMPOSITE_EXTRACT, OP_DECORATE, OP_EXT_INST,
    OP_FADD, OP_FMUL, OP_FNEGATE, OP_FORD_EQUAL, OP_FORD_GREATER_THAN, OP_FORD_GREATER_THAN_EQUAL,
    OP_FORD_LESS_THAN, OP_FORD_LESS_THAN_EQUAL, OP_FORD_NOT_EQUAL, OP_IMAGE, OP_IMAGE_FETCH,
    OP_IMAGE_QUERY_LEVELS, OP_IMAGE_QUERY_SIZE_LOD, OP_IMAGE_SAMPLE_EXPLICIT_LOD,
    OP_IMAGE_SAMPLE_IMPLICIT_LOD, OP_KILL, OP_LABEL, OP_LOAD, OP_LOGICAL_AND, OP_LOGICAL_NOT,
    OP_LOOP_MERGE, OP_RETURN, OP_SELECT, OP_SELECTION_MERGE, OP_SHIFT_RIGHT_LOGICAL, OP_STORE,
    OP_SWITCH, OP_UGREATER_THAN, OP_UGREATER_THAN_EQUAL, OP_ULESS_THAN, push_op,
};
use crate::backend::spirv::types::SpvCapabilities;
use crate::contract::{AlphaTestFunc, ColorOutputType, ShaderError, ShaderStage};
use crate::ir::{AttrId, BlockId, Inst, IrProgram, SysVal, ValueId};

pub(super) fn input_var_key(stage: ShaderStage, attr: AttrId) -> Option<(VarKey, u32)> {
    match (stage, attr) {
        (ShaderStage::Fragment, AttrId::Position(c)) if c < 4 => {
            Some((VarKey::InputPosition, u32::from(c)))
        }
        (ShaderStage::Fragment, AttrId::PointCoord(c)) if c < 2 => {
            Some((VarKey::InputPointCoord, u32::from(c)))
        }
        (ShaderStage::Vertex | ShaderStage::Fragment, AttrId::Generic(loc, c)) if c < 4 => {
            Some((VarKey::InputGeneric(loc), u32::from(c)))
        }
        _ => None,
    }
}

pub(super) fn output_var_key(stage: ShaderStage, attr: AttrId) -> Option<(VarKey, u32)> {
    match (stage, attr) {
        (ShaderStage::Vertex, AttrId::Position(c)) if c < 4 => {
            Some((VarKey::OutputPosition, u32::from(c)))
        }
        (ShaderStage::Vertex, AttrId::PointSize) => Some((VarKey::OutputPointSize, 0)),
        (ShaderStage::Vertex, AttrId::Generic(loc, c)) if c < 4 => {
            Some((VarKey::OutputGeneric(loc), u32::from(c)))
        }
        (ShaderStage::Fragment, AttrId::ColorTarget(rt, c)) if c < 4 => {
            Some((VarKey::OutputColor(rt), u32::from(c)))
        }
        (ShaderStage::Fragment, AttrId::FragDepth) => Some((VarKey::OutputFragDepth, 0)),
        (ShaderStage::Fragment, AttrId::SampleMask) => Some((VarKey::OutputSampleMask, 0)),
        _ => None,
    }
}

fn emit_vertex_return_epilogue(b: &mut SpirvBuilder<'_>) -> Result<(), ShaderError> {
    let Some(&pos_var) = b.io_vars.get(&VarKey::OutputPosition) else {
        return Ok(());
    };
    if !b.config.viewport_swizzle.is_identity() {
        let lanes = b.config.viewport_swizzle.lanes();
        if lanes.iter().any(|&lane| lane >= 8) {
            return Err(ShaderError::InvalidSpirv {
                word_offset: 0,
                reason: "viewport swizzle lane out of range (must be < 8)",
            });
        }
        let loaded_pos = b.alloc_id();
        push_op(&mut b.body, OP_LOAD, &[b.ty_vec4_f32, loaded_pos, pos_var]);
        let mut comps = [0u32; 4];
        for (dst, &lane) in comps.iter_mut().zip(lanes.iter()) {
            let src_idx = u32::from(lane >> 1);
            let extracted = b.alloc_id();
            push_op(
                &mut b.body,
                OP_COMPOSITE_EXTRACT,
                &[b.ty_f32, extracted, loaded_pos, src_idx],
            );
            *dst = if (lane & 1) != 0 {
                let neg = b.alloc_id();
                push_op(&mut b.body, OP_FNEGATE, &[b.ty_f32, neg, extracted]);
                neg
            } else {
                extracted
            };
        }
        let swizzled = b.alloc_id();
        push_op(
            &mut b.body,
            OP_COMPOSITE_CONSTRUCT,
            &[
                b.ty_vec4_f32,
                swizzled,
                comps[0],
                comps[1],
                comps[2],
                comps[3],
            ],
        );
        push_op(&mut b.body, OP_STORE, &[pos_var, swizzled]);
    }
    if b.config.convert_depth_mode_minus_one_to_one {
        let depth_pos = b.alloc_id();
        let z_val = b.alloc_id();
        let w_val = b.alloc_id();
        let sum_val = b.alloc_id();
        let half_val = b.const_f32(0.5_f32.to_bits());
        let scaled_z = b.alloc_id();
        let idx_z = b.const_u32(2);
        let ptr_z = b.alloc_id();
        push_op(&mut b.body, OP_LOAD, &[b.ty_vec4_f32, depth_pos, pos_var]);
        push_op(
            &mut b.body,
            OP_COMPOSITE_EXTRACT,
            &[b.ty_f32, z_val, depth_pos, 2],
        );
        push_op(
            &mut b.body,
            OP_COMPOSITE_EXTRACT,
            &[b.ty_f32, w_val, depth_pos, 3],
        );
        push_op(&mut b.body, OP_FADD, &[b.ty_f32, sum_val, z_val, w_val]);
        push_op(
            &mut b.body,
            OP_FMUL,
            &[b.ty_f32, scaled_z, sum_val, half_val],
        );
        push_op(
            &mut b.body,
            OP_ACCESS_CHAIN,
            &[b.ty_ptr_out_f32, ptr_z, pos_var, idx_z],
        );
        push_op(&mut b.body, OP_STORE, &[ptr_z, scaled_z]);
    }
    Ok(())
}

fn emit_return_epilogue(b: &mut SpirvBuilder<'_>) -> Result<bool, ShaderError> {
    if b.stage == ShaderStage::Vertex {
        emit_vertex_return_epilogue(b)?;
        return Ok(false);
    }
    if b.stage != ShaderStage::Fragment {
        return Ok(false);
    }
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
    let keep_lbl = b.alloc_id();
    let kill_lbl = b.alloc_id();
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
    push_op(&mut b.body, OP_SELECTION_MERGE, &[keep_lbl, 0]);
    push_op(
        &mut b.body,
        OP_BRANCH_CONDITIONAL,
        &[pass, keep_lbl, kill_lbl],
    );
    push_op(&mut b.body, OP_LABEL, &[kill_lbl]);
    push_op(&mut b.body, OP_KILL, &[]);
    push_op(&mut b.body, OP_LABEL, &[keep_lbl]);
    Ok(false)
}

pub(super) fn emit_terminator_inst(
    b: &mut SpirvBuilder<'_>,
    inst: &Inst,
    block_labels: &BTreeMap<BlockId, u32>,
    val_map: &BTreeMap<ValueId, u32>,
) -> Result<bool, ShaderError> {
    match *inst {
        Inst::Discard => push_op(&mut b.body, OP_KILL, &[]),
        Inst::Return => {
            if !emit_return_epilogue(b)? {
                push_op(&mut b.body, OP_RETURN, &[]);
            }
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
    let (var_id, vec4_count) =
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
            b.ty_ptr_uniform_u32,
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

pub(super) fn emit_sysval_inst(b: &mut SpirvBuilder, sv: SysVal) -> Result<u32, ShaderError> {
    let res_id = match sv {
        SysVal::VertexIndex | SysVal::InstanceIndex => {
            if b.stage != ShaderStage::Vertex {
                return Err(ShaderError::InvalidSpirv {
                    word_offset: 0,
                    reason: "VertexIndex/InstanceIndex only valid in vertex stage",
                });
            }
            let key = if sv == SysVal::VertexIndex {
                VarKey::InputVertexIndex
            } else {
                VarKey::InputInstanceIndex
            };
            let var_id = b.declare_io_var(key)?;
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
        SysVal::LocalInvocationId(comp) | SysVal::WorkgroupId(comp) => {
            if b.stage != ShaderStage::Compute {
                return Err(ShaderError::InvalidSpirv {
                    word_offset: 0,
                    reason: "LocalInvocationId/WorkgroupId only valid in compute stage",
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
    };
    Ok(res_id)
}

pub(super) fn emit_tex_inst(
    b: &mut SpirvBuilder,
    inst: &Inst,
    val_map: &BTreeMap<ValueId, u32>,
) -> Result<Option<u32>, ShaderError> {
    let res = match *inst {
        Inst::SampleTex2d {
            cbuf_binding,
            cbuf_byte_offset,
            coord_u,
            coord_v,
        } => {
            if b.stage != ShaderStage::Fragment {
                return Err(ShaderError::InvalidSpirv {
                    word_offset: 0,
                    reason: "implicit-LOD SampleTex2d only valid in fragment stage",
                });
            }
            let var_id = b.lookup_tex2d_var(cbuf_binding, cbuf_byte_offset)?;
            let lu = lookup_val(coord_u, val_map)?;
            let lv = lookup_val(coord_v, val_map)?;
            let ty_si = b.ty_sampled_image_2d();
            let ty_v2f = b.ty_vec2_f32();
            let si_id = b.alloc_id();
            let coord_id = b.alloc_id();
            let res_id = b.alloc_id();
            push_op(&mut b.body, OP_LOAD, &[ty_si, si_id, var_id]);
            push_op(
                &mut b.body,
                OP_COMPOSITE_CONSTRUCT,
                &[ty_v2f, coord_id, lu, lv],
            );
            push_op(
                &mut b.body,
                OP_IMAGE_SAMPLE_IMPLICIT_LOD,
                &[b.ty_vec4_f32, res_id, si_id, coord_id],
            );
            res_id
        }
        Inst::FetchTex2d {
            cbuf_binding,
            cbuf_byte_offset,
            coord_x,
            coord_y,
            lod,
        } => {
            let var_id = b.lookup_tex2d_var(cbuf_binding, cbuf_byte_offset)?;
            let lx = lookup_val(coord_x, val_map)?;
            let ly = lookup_val(coord_y, val_map)?;
            let ll = lookup_val(lod, val_map)?;
            let ty_si = b.ty_sampled_image_2d();
            let ty_img = b.ty_image_2d();
            let ty_v2u = b.ty_vec2_u32();
            let si_id = b.alloc_id();
            let img_id = b.alloc_id();
            let coord_id = b.alloc_id();
            let res_id = b.alloc_id();
            push_op(&mut b.body, OP_LOAD, &[ty_si, si_id, var_id]);
            push_op(&mut b.body, OP_IMAGE, &[ty_img, img_id, si_id]);
            push_op(
                &mut b.body,
                OP_COMPOSITE_CONSTRUCT,
                &[ty_v2u, coord_id, lx, ly],
            );
            push_op(
                &mut b.body,
                OP_IMAGE_FETCH,
                &[
                    b.ty_vec4_f32,
                    res_id,
                    img_id,
                    coord_id,
                    IMAGE_OPERAND_LOD,
                    ll,
                ],
            );
            res_id
        }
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
            coord_u,
            coord_v,
            ddx_x,
            ddx_y,
            ddy_x,
            ddy_y,
        } => {
            let var_id = b.lookup_tex2d_var(cbuf_binding, cbuf_byte_offset)?;
            let (lu, lv) = (lookup_val(coord_u, val_map)?, lookup_val(coord_v, val_map)?);
            let horiz_0 = lookup_val(ddx_x, val_map)?;
            let horiz_1 = lookup_val(ddx_y, val_map)?;
            let vert_0 = lookup_val(ddy_x, val_map)?;
            let vert_1 = lookup_val(ddy_y, val_map)?;
            let ty_si = b.ty_sampled_image_2d();
            let ty_v2f = b.ty_vec2_f32();
            let si_id = b.alloc_id();
            let coord_id = b.alloc_id();
            let horiz_grad = b.alloc_id();
            let vert_grad = b.alloc_id();
            let res_id = b.alloc_id();
            push_op(&mut b.body, OP_LOAD, &[ty_si, si_id, var_id]);
            push_op(
                &mut b.body,
                OP_COMPOSITE_CONSTRUCT,
                &[ty_v2f, coord_id, lu, lv],
            );
            push_op(
                &mut b.body,
                OP_COMPOSITE_CONSTRUCT,
                &[ty_v2f, horiz_grad, horiz_0, horiz_1],
            );
            push_op(
                &mut b.body,
                OP_COMPOSITE_CONSTRUCT,
                &[ty_v2f, vert_grad, vert_0, vert_1],
            );
            push_op(
                &mut b.body,
                OP_IMAGE_SAMPLE_EXPLICIT_LOD,
                &[
                    b.ty_vec4_f32,
                    res_id,
                    si_id,
                    coord_id,
                    IMAGE_OPERAND_GRAD,
                    horiz_grad,
                    vert_grad,
                ],
            );
            res_id
        }
        Inst::QueryTex2dSize {
            cbuf_binding,
            cbuf_byte_offset,
            lod,
            component,
        } => {
            if component >= 2 {
                return Err(ShaderError::InvalidSpirv {
                    word_offset: 0,
                    reason: "invalid QueryTex2dSize component index",
                });
            }
            let var_id = b.lookup_tex2d_var(cbuf_binding, cbuf_byte_offset)?;
            let ll = lookup_val(lod, val_map)?;
            b.capabilities.enable(SpvCapabilities::IMAGE_QUERY);
            let ty_si = b.ty_sampled_image_2d();
            let ty_img = b.ty_image_2d();
            let ty_v2u = b.ty_vec2_u32();
            let si_id = b.alloc_id();
            let img_id = b.alloc_id();
            let size_id = b.alloc_id();
            let res_id = b.alloc_id();
            push_op(&mut b.body, OP_LOAD, &[ty_si, si_id, var_id]);
            push_op(&mut b.body, OP_IMAGE, &[ty_img, img_id, si_id]);
            push_op(
                &mut b.body,
                OP_IMAGE_QUERY_SIZE_LOD,
                &[ty_v2u, size_id, img_id, ll],
            );
            push_op(
                &mut b.body,
                OP_COMPOSITE_EXTRACT,
                &[b.ty_u32, res_id, size_id, u32::from(component)],
            );
            res_id
        }
        Inst::QueryTex2dLevels {
            cbuf_binding,
            cbuf_byte_offset,
        } => {
            let var_id = b.lookup_tex2d_var(cbuf_binding, cbuf_byte_offset)?;
            b.capabilities.enable(SpvCapabilities::IMAGE_QUERY);
            let ty_si = b.ty_sampled_image_2d();
            let ty_img = b.ty_image_2d();
            let si_id = b.alloc_id();
            let img_id = b.alloc_id();
            let res_id = b.alloc_id();
            push_op(&mut b.body, OP_LOAD, &[ty_si, si_id, var_id]);
            push_op(&mut b.body, OP_IMAGE, &[ty_img, img_id, si_id]);
            push_op(
                &mut b.body,
                OP_IMAGE_QUERY_LEVELS,
                &[b.ty_u32, res_id, img_id],
            );
            res_id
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
        if b.config.fixed_state_point_size.is_some() {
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

/// Emits exact 24-bit UNORM quantization of an `f32` depth value `raw_z` (`D-Î”14-1` Â§2/Â§3.1),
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
/// per SPIR-V Â§2.16.1.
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
